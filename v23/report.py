"""Render local V2.3 experiment snapshots. No model imports or network access.

python v23/report.py --runs RUNS --out REPORT.html
Use --unseal only for the final, report-only review. The default HTML never
contains holdout/diagnostic scores, condition strings or pair statistics.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPEN = ('development', 'calibration')
DOMAINS = OPEN + ('holdout', 'visual', 'fihi', 'real17', 'stress', 'dsp')
MODES = ('main', 'nohard', 'roots', 'tail')
RATES = 'recall fpr reject precision f1 auc macro_recall macro_fpr macro_reject macro_auc'.split()
COUNTS = 'n_pos n_neg tp fp fn tn'.split()
HISTORY = 'step loss positive negative lr elapsed_sec'.split()


def number(value):
    return value if type(value) in (float, int) and math.isfinite(value) else None


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def snapshot(root, unseal=False):
    domains = DOMAINS if unseal else OPEN
    models = {m['id']: m for m in load(HERE / 'models.json')}
    plans = sorted(load(HERE / 'plans.json'), key=lambda p: p['id'])
    notices = []

    def warn(path, message):
        notices.append(f'{path.relative_to(root).as_posix()} · {message}')

    def summary(folder):
        path = folder / 'summary.json'
        result = {'rows': [], 'pairs': [], 'meta': {}}
        if not path.is_file():
            if (folder / 'done.json').exists():
                warn(path, '存在完成标记，缺少汇总')
            return result
        try:
            raw = path.read_bytes()
            doc = json.loads(raw.decode('utf-8-sig'))
            done = folder / 'done.json'
            if done.exists():
                meta = load(done)
                if meta.get('summary') and meta['summary'] != hashlib.sha256(raw).hexdigest():
                    warn(path, '摘要校验失败，未计入')
                    return result
                result['meta'] = {k: number(meta.get(k)) for k in ('parameters', 'elapsed', 'peak_bytes')}
            else:
                warn(path, '缺少完成标记，按现有汇总展示，发布前请核验')
            if not isinstance(doc['rows'], list):
                raise ValueError('rows')
            seen = {}
            for row in doc['rows']:
                if not isinstance(row, dict) or row.get('domain') not in domains:
                    continue
                k, regime = row.get('k'), row.get('regime')
                scene = row.get('scene', '__all__')
                if regime not in ('recalibrated', 'locked_pre') or k not in range(1, 5) or not isinstance(scene, str):
                    continue
                if not unseal and scene not in ('__all__', 'without_warning'):
                    continue
                key = row['domain'], k, regime, scene
                if key in seen:
                    seen[key] = None
                    warn(path, '同一域、K、阈值与场景有重复行，已排除该项')
                    continue
                clean = dict(domain=row['domain'], k=k, regime=regime, scene=scene)
                for field in COUNTS + RATES + ['threshold']:
                    v = number(row.get(field))
                    if v is not None and ((field in RATES and not 0 <= v <= 1)
                                          or (field in COUNTS and (v < 0 or int(v) != v))):
                        v = None
                        warn(path, f'{field} 越界，显示为空')
                    clean[field] = v
                seen[key] = clean
            result['rows'] = [r for r in seen.values() if r is not None]
            if unseal:
                for d in ('fihi', 'stress'):
                    for r in doc.get(d + '_pairs', []):
                        if not isinstance(r, dict) or r.get('domain') != d:
                            continue
                        item = {k: number(r.get(k)) for k in
                                'k pairs positive_wins ties mean_positive_minus_control positive parents mean_score_delta accept_rate_delta accept_to_reject reject_to_accept'.split()}
                        item.update(domain=d, scene=str(r.get('scene', '')), regime=r.get('regime'))
                        result['pairs'].append(item)
            if not result['rows']:
                warn(path, '没有可展示的有效行')
        except (ValueError, OSError, TypeError, AttributeError, KeyError, OverflowError):
            warn(path, '文件未完成或格式异常，未计入')
            return {'rows': [], 'pairs': [], 'meta': {}}
        return result

    def history(folder):
        file = folder / 'history.csv'
        if not file.is_file():
            return []
        points = []
        try:
            with file.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if not set(HISTORY).issubset(reader.fieldnames or []):
                    raise ValueError('header')
                for row in reader:
                    point = [float(row[key]) for key in HISTORY]
                    if not all(math.isfinite(v) for v in point) or (points and point[0] <= points[-1][0]):
                        raise ValueError('sequence')
                    points.append(point)
        except (ValueError, OSError, TypeError, csv.Error, KeyError):
            warn(file, '训练曲线可能不完整，仅显示连续可读的前段')
        return points

    data = []
    for plan in plans:
        idx = plan['id']
        m = models[idx]
        folder = root / str(idx)
        entry = {key: m.get(key) for key in
                 'id name repo revision file sha256 dim frames4 cpu_ms4 p95_ms4 bytes loaded terms'.split()}
        entry.update(plan=plan, pre=summary(folder / 'pre'), experiments=[])
        for mode in MODES:
            parent = folder if mode == 'main' else folder / mode
            dirs = [p for p in parent.glob('s*') if p.is_dir() and re.fullmatch(r's-?\d+', p.name)]
            for seed in sorted(dirs, key=lambda p: int(p.name[1:])):
                entry['experiments'].append(dict(seed=seed.name[1:], mode=mode,
                                                 post=summary(seed / 'post'), log=history(seed)))
        data.append(entry)
    return dict(models=data, notices=notices, domains=domains, unseal=unseal)


def render(runs, out, unseal=False):
    payload = snapshot(runs, unseal)
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    safe = raw.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    template = (HERE / 'report.html').read_text(encoding='utf-8')
    html = template.replace('@@SNAPSHOT@@', safe)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding='utf-8')
    print(f"已生成 {out}，模型 {len(payload['models'])}，读取提醒 {len(payload['notices'])}，"
          + ('含最终留出与专项结果' if unseal else '仅展示校准与开发'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True, type=Path, help='实验输出根目录，允许空目录预览')
    parser.add_argument('--out', required=True, type=Path, help='独立 HTML 报告')
    parser.add_argument('--unseal', action='store_true', help='仅最终审查时包含实录留出与专项评测结果')
    args = parser.parse_args()
    render(args.runs, args.out, args.unseal)
