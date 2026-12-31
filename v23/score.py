"""V2.3 fixed trial scorer. No model, fitting, downloads or waveform reads.

Call evaluate(data, embeddings, output) once for pre, then supply that output
directory as baseline for post. A score is the cosine between the query and
the normalized mean of the first K unit registration vectors. Each K has one
global threshold: calibration positive 44 of 48 in descending order. Ties pass.
The locked_pre view uses exactly the pre thresholds, even for post calibration.

rows in summary.json are per split, shot, regime and scene. __all__ is the
primary row. Additional overlapping scenes must not be summed. Macro rates
average target-specific rates over targets with a defined denominator. All
rates are fractions; JSON null means undefined. Scores do not describe false
alarms per hour. Never pool K values or domains. Holdout and diagnostics are
report-only and must not be used to choose models, thresholds or checkpoints.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

VERSION = "v23-cosine-1"
SHOTS = (1, 2, 3, 4)
COUNTS = {
    "calibration": (48, 240), "development": (48, 240), "holdout": (48, 240),
    "visual": (762, 26166), "fihi": (98, 98), "real17": (0, 1728),
    "stress": (192, 960), "dsp": (64, 64),
}
# Byte digests from the distributed V2.3 snapshot. These also pin registration
# order, all query links, pair ids, flags and labels, not merely record counts.
FROZEN = {
    "catalog": "f740035a3cbf839a189c343f5179e3ad34e325a6f9ef85f2d110627667fe8bb4",
    "internal": "65591b548b30bfd6e6756807932fe2083d3f5375e7f5408cfde74fbd75d567ec",
    "visual": "4f955d70cbcd7e84a46f9fb08b7d1cbb822c7914c643c3e538b28c4e7d5c1e8a",
    "fihi": "e539a2f5030015d7e66e43bbe246dcf9a58c189da1c5c88d54684959d742f590",
    "real17": "29995232a36f217c2dd97b64a2ef8bd85857c836f50181c16ba3f9ddebe5056f",
    "stress": "ea3ac61e16b81b6ac55ee70b898acca1b98611401c9e7612a2dfb0916fb4673a",
    "dsp": "c05df422034ea3b6f82738c300fbc977a6b983d5530d1de3519e7804bac2f90f",
}


def _read(path, name):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN[name]:
        raise ValueError(f"Frozen V2.3 file does not match: {path}")
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))


def _trials(data):
    root = data / "eval"
    ids = {r["audio_id"] for r in _read(root / "catalog.csv", "catalog")
           if r["role"] != "reference"}  # FiHi's unused fifth reference
    if len(ids) != 2242:
        raise ValueError("Unexpected active audio count")
    groups = defaultdict(list)
    used = set()
    for name in FROZEN:
        if name == "catalog":
            continue
        for r in _read(root / "release" / name / "trials.csv", name):
            k = int(r["shot"])
            reg = r["registration"].split("|")
            if len(set(reg)) != k or len(reg) != k or r["query"] in reg:
                raise ValueError(f"Invalid registration: {r}")
            used.update(reg)
            used.add(r["query"])
            groups[r["split"], k].append(r)
    if used != ids:
        raise ValueError("Trial/catalog ID mismatch")
    actual = {key: (sum(r["positive"] == "1" for r in g),
                    sum(r["positive"] == "0" for r in g)) for key, g in groups.items()}
    if actual != {(d, k): n for d, n in COUNTS.items() for k in SHOTS}:
        raise ValueError(f"Invalid trial counts: {actual}")
    return ids, groups


def _unit(x, label):
    a = np.asarray(x)
    if a.ndim != 1 or a.dtype.kind not in "fiu":
        raise ValueError(f"Expected 1-D real embedding for {label}")
    a = a.astype(np.float64, copy=False)
    norm = np.linalg.norm(a)
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError(f"Invalid norm for {label}")
    return a / norm


def _scores(trials, vectors, templates):
    values = np.empty(len(trials), dtype=np.float64)
    for i, r in enumerate(trials):
        key = r["registration"]
        if key not in templates:
            center = np.mean([vectors[a] for a in key.split("|")], axis=0)
            templates[key] = _unit(center, key)
        values[i] = templates[key] @ vectors[r["query"]]
    return values


def _threshold(scores, positive):
    values = np.sort(scores[positive])
    if values.size != 48 or not np.isfinite(values).all():
        raise ValueError("Expected 48 finite calibration positives")
    return float(values[-44])


def _locked(baseline):
    doc = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
    if (doc["format_version"] != VERSION or doc["frozen_sha256"] != FROZEN
            or doc["baseline"] is not None):
        raise ValueError("Baseline must be a pre result from this protocol")
    limits = doc["thresholds"]["recalibrated"]
    if set(limits) != {str(k) for k in SHOTS}:
        raise ValueError("Baseline shot keys differ")
    for k, value in limits.items():
        if (type(value) not in (int, float) or not math.isfinite(value)
                or abs(value) > 1 + 1e-10):
            raise ValueError(f"Invalid baseline threshold for K={k}")
        cal = [r for r in doc["rows"] if r["domain"] == "calibration" and
               r["scene"] == "__all__" and r["regime"] == "recalibrated"
               and r["k"] == int(k)]
        if (len(cal) != 1 or cal[0]["threshold"] != value
                or cal[0]["n_pos"] != 48 or not 44 <= cal[0]["tp"] <= 48):
            raise ValueError(f"Inconsistent pre calibration for K={k}")
    return limits


def _ratio(top, bottom):
    return top / bottom if bottom else None


def _auc(scores, positive):
    """P(positive > negative) with 1/2 credit for each tied score."""
    p, n = scores[positive], np.sort(scores[~positive])
    if not p.size or not n.size:
        return None
    below = np.searchsorted(n, p, side="left")
    through = np.searchsorted(n, p, side="right")
    return float(np.mean(below + through) / (2 * n.size))


def _metrics(scores, positive, threshold):
    accept = scores >= threshold
    p = int(positive.sum())
    n = len(scores) - p
    tp = int((accept & positive).sum())
    fp = int(accept.sum()) - tp
    fn, tn = p - tp, n - fp
    return dict(n_pos=p, n_neg=n, tp=tp, fp=fp, tn=tn, fn=fn,
                recall=_ratio(tp, p), fpr=_ratio(fp, n), reject=_ratio(tn, n),
                precision=_ratio(tp, tp + fp), f1=_ratio(2*tp, 2*tp + fp + fn),
                auc=_auc(scores, positive))


def _scenes(domain, trials):
    yield "__all__", np.arange(len(trials))
    if domain in ("calibration", "development", "holdout"):
        yield "without_warning", np.array([r["weak_pair"] == "0" for r in trials])
        return
    if domain == "visual":
        yield "no_fullscale", np.array([r["registration_fullscale"] ==
                                        r["query_fullscale"] == "0" for r in trials])
    conditions = defaultdict(list)
    for i, r in enumerate(trials):
        conditions[r["condition"]].append(i)
    yield from sorted(conditions.items())


def _aggregate(trials, scores, labels, key, by_target):
    targets = np.asarray([r["target"] for r in trials])
    for scene, indexes in _scenes(key["domain"], trials):
        which = targets[indexes]
        sub, pos = scores[indexes], labels[indexes]
        fields = dict(**key, scene=scene)
        stats = _metrics(sub, pos, key["threshold"])
        details = []
        for target in np.unique(which):
            m = which == target
            details.append(dict(**fields, target=str(target),
                                **_metrics(sub[m], pos[m], key["threshold"])))
        by_target.extend(details)
        for metric in ("recall", "fpr", "reject", "auc"):
            rates = [d[metric] for d in details if d[metric] is not None]
            stats["macro_" + metric] = _ratio(sum(rates), len(rates))
            stats["targets_" + metric] = len(rates)
        yield dict(**fields, **stats)


def _paired(domain, trials, scores, key, original):
    """Stress: compare each transformed query to its own holdout parent.
    FiHi: compare bell vs same-recording control. No unpaired pooling.
    """
    if domain == "fihi":
        pairs = defaultdict(dict)
        for r, v in zip(trials, scores):
            pairs[r["pair"]][r["positive"]] = float(v)
        if len(pairs) != 98 or any(set(p) != {"0", "1"} for p in pairs.values()):
            raise ValueError("Incomplete FiHi pairs")
        diff = [p["1"] - p["0"] for p in pairs.values()]
        return [dict(**key, pairs=len(diff),
                     positive_wins=sum(x > 0 for x in diff),
                     ties=sum(x == 0 for x in diff),
                     mean_positive_minus_control=float(np.mean(diff)))]
    if domain != "stress":
        return []
    th = key["threshold"]
    changes = defaultdict(lambda: defaultdict(list))
    for r, v in zip(trials, scores):
        a = original[r["target"], r["pair"]]
        changes[r["condition"], r["positive"]][r["pair"]].append(
            [v - a, int(v >= th) - int(a >= th), a >= th > v, a < th <= v])
    rows = []
    for (condition, positive), parents in sorted(changes.items()):
        if len(parents) != 48 or any(len(z) != (1 if positive == "1" else 5)
                                    for z in parents.values()):
            raise ValueError("Incomplete stress parent comparisons")
        delta, rate, lost, gained = np.mean(
            [np.mean(z, axis=0) for z in parents.values()], axis=0)
        rows.append(dict(**key, scene=condition, positive=int(positive),
                         parents=len(parents), mean_score_delta=float(delta),
                         accept_rate_delta=float(rate), accept_to_reject=float(lost),
                         reject_to_accept=float(gained)))
    return rows


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(data: Path, embeddings: dict[str, np.ndarray], output: Path,
             baseline: Path | None = None) -> dict:
    """Write summary.json, per_target.csv and scores.csv. Pre uses baseline=None."""
    data, output = Path(data), Path(output)
    if output.resolve().is_relative_to(data.resolve()):
        raise ValueError("Write results outside the frozen dataset")
    if baseline is not None and output.resolve() == Path(baseline).resolve():
        raise ValueError("Post output must not overwrite pre")
    # A crash after scoring but before train caching leaves an unfinished
    # summary. The worker commits done.json last and can retry until then.
    if (output / "done.json").exists():
        raise FileExistsError(output / "done.json")
    ids, groups = _trials(data)
    missing = ids.difference(embeddings)
    if missing:
        raise ValueError(f"Missing {len(missing)} embeddings: {sorted(missing)[:5]}")
    vectors = {a: _unit(embeddings[a], a) for a in sorted(ids)}
    if len({v.size for v in vectors.values()}) != 1:
        raise ValueError("Embedding dimensions differ")
    limits = {"recalibrated": {}}
    if baseline is not None:
        limits["locked_pre"] = _locked(Path(baseline))
    templates, cache = {}, {}
    for k in SHOTS:
        trials = groups["calibration", k]
        s = _scores(trials, vectors, templates)
        y = np.array([r["positive"] == "1" for r in trials])
        limits["recalibrated"][str(k)] = _threshold(s, y)
        cache[k] = (s, y)
    result = dict(format_version=VERSION, frozen_sha256=FROZEN,
                  baseline=None if baseline is None else str(baseline),
                  thresholds=limits, n_embeddings=len(ids),
                  n_trials=sum(map(len, groups.values())), rows=[],
                  stress_pairs=[], fihi_pairs=[])
    output.mkdir(parents=True, exist_ok=True)
    by_target = []
    with (output / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "k", "target", "registration", "query", "positive",
                    "condition", "pair", "score", *["accept_" + x for x in limits]])
        for k in SHOTS:
            original = {}
            for domain in COUNTS:
                trials = groups[domain, k]
                if domain == "calibration":
                    s, y = cache[k]
                else:
                    s = _scores(trials, vectors, templates)
                    y = np.array([r["positive"] == "1" for r in trials])
                if domain == "holdout":
                    original = {(r["target"], r["query"]): v for r, v in zip(trials, s)}
                for r, v in zip(trials, s):
                    w.writerow([domain, k, r["target"], r["registration"], r["query"],
                                r["positive"], r.get("condition", ""), r.get("pair", ""),
                                float(v), *[int(v >= t[str(k)]) for t in limits.values()]])
                for regime, t in limits.items():
                    key = dict(regime=regime, k=k, domain=domain, threshold=t[str(k)])
                    result["rows"].extend(_aggregate(trials, s, y, key, by_target))
                    if domain in ("stress", "fihi"):
                        result[domain + "_pairs"].extend(_paired(domain, trials, s, key, original))
    _csv(output / "per_target.csv", by_target)
    pending = output / "summary.json.partial"
    pending.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf-8")
    pending.replace(output / "summary.json")
    return result
