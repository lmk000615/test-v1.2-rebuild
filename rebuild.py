"""Offline replay of test v1.2. No automatic change of mode or assignments."""
import argparse, csv, hashlib, io, json, math, os, shutil, wave, zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sid_report import render, table

SNAP = Path(__file__).with_name('snapshot.zip')
DIGEST = 'b32dc34f889b06341d30fd45cc6bbcb2957e731393141a032d9d7afafaa0ddcc'
FIELDS = 'audio_id pack raw_path raw_sha256 txt_sha256 pcm_sha256'.split()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe(root, name):
    path = root / name
    check(not Path(name).anchor and '..' not in Path(name).parts and ':' not in name, name)
    return path


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('xb') as out:
        out.write(data)


def dump_csv(path, rows, fields):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def snapshot(mode):
    check(sha(SNAP.read_bytes()) == DIGEST, 'snapshot.zip SHA256 mismatch')
    with zipfile.ZipFile(SNAP) as z:
        index = json.loads(z.read('index.json'))[mode]
        return {name: z.read(key) for name, key in index.items()}


def records(data, name):
    return list(csv.DictReader(io.StringIO(data['04_metadata/'+name+'.csv'].decode('utf-8-sig'))))


def match(roots, rows, originals):
    needed = {r['raw_sha256'] for r in rows} | set(originals.values())
    needed.update(r['txt_sha256'] for r in rows if r['pack'] != 'OpenSource')
    found = {}

    def probe(p):
        try:
            if p.is_file() and not p.is_symlink():
                return sha(p.read_bytes()), p
        except OSError as err:
            print('Unreadable', p, err)
        return None, p

    with ThreadPoolExecutor(6) as pool:
        for root in roots:
            check(root.is_dir(), root)
            for folder, _, names in os.walk(root):
                paths = [Path(folder)/n for n in names if n.lower().endswith(('.wav', '.txt'))]
                for h, p in pool.map(probe, paths):
                    if h in needed:
                        found.setdefault(h, p)
    missing = []
    for r in rows:
        k = r['audio_id']
        if r['raw_sha256'] not in found and originals.get(k) not in found:
            missing.append(dict(r, file='wav', original_sha256=originals.get(k, '')))
        if k not in originals and r['txt_sha256'] not in found:
            missing.append(dict(r, file='txt'))
    print('Missing files by pack and type', dict(Counter((r['pack'], r['file']) for r in missing)), flush=True)
    return found, missing


def pack(samples):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setparams((1, 2, 16000, 0, 'NONE', ''))
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def convert(path):
    from scipy.signal import resample_poly
    with wave.open(str(path), 'rb') as w:
        check(w.getnchannels() == 1 and w.getsampwidth() == 2, path)
        fs = w.getframerate()
        m = math.gcd(fs, 16000)
        x = np.frombuffer(w.readframes(w.getnframes()), '<i2')
        return pack(np.clip(np.rint(resample_poly(x.astype('f'), 16000//m, fs//m)), -32768, 32767).astype('<i2'))


def audio(root, r, found, originals, events):
    k = r['audio_id']
    raw = safe(root/'01_raw', r['raw_path'])
    txt = raw.with_suffix('.txt')
    if found is None:
        wav, annotation = raw.read_bytes(), txt.read_bytes()
    else:
        source = found.get(r['raw_sha256'])
        wav = source.read_bytes() if source else convert(found[originals[k]])
        if k in originals:
            e = events[k]
            line = '起始\t结束\t标签/说明\t发生次数\r\n'
            if e['eligible_interval'] == '1':
                line += f"{e['raw_start']}\t{e['raw_end']}\t{r['device']}\t1\r\n"
            annotation = line.encode('utf-8-sig')
        else:
            annotation = found[r['txt_sha256']].read_bytes()
    check(sha(wav) == r['raw_sha256'] and sha(annotation) == r['txt_sha256'], k+' source mismatch')
    if found is not None:
        write(raw, wav)
        write(txt, annotation)
    if not r['clip_path']:
        check(k == 'U055536', k)
        return
    with wave.open(io.BytesIO(wav)) as w:
        check(w.getframerate() == 16000 and w.getsampwidth() == 2, k)
        x = np.frombuffer(w.readframes(w.getnframes()), '<i2').reshape(-1, w.getnchannels())
    mono = x[:,0] if x.shape[1] == 1 else np.rint(x.mean(1)).astype('<i2')
    clip = pack(mono[int(r['clip_start']):int(r['clip_end'])])
    path = safe(root, r['clip_path'])
    check(sha(clip) == r['clip_sha256'], k+' clip mismatch')
    if found is None:
        check(path.read_bytes() == clip, path)
    else:
        write(path, clip)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['scan', 'build', 'verify'])
    p.add_argument('--mode', choices=['full','base'], default='full')
    p.add_argument('--roots', nargs='+', type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    data = snapshot(args.mode)
    rows = records(data, 'final_labels')
    originals = {r['audio_id']: r['SHA256'] for r in records(data, 'opensource_sources')} if args.mode == 'full' else {}
    events = {r['audio_id']: r for r in records(data, 'events') if r['audio_id'] in originals}
    out = args.out.resolve()
    build = args.command == 'build'
    found = None
    if args.command != 'verify':
        check(args.roots, 'Supply --roots')
        found, missing = match(args.roots, rows, originals)
        if missing or args.command == 'scan':
            report = out.with_name(out.name+'.missing.csv')
            report.parent.mkdir(parents=True, exist_ok=True)
            if report.exists():
                from uuid import uuid4
                report = report.with_name(out.name+'.'+uuid4().hex[:8]+'.missing.csv')
            dump_csv(report, missing, FIELDS+['file','original_sha256'])
            print('Scan', len(rows), 'records. Missing', len(missing), report)
            raise SystemExit(2 if missing else 0)
    root = out.with_name(out.name+'.building') if build else out
    if build:
        check(not out.exists(), 'Use a new output directory')
        root.mkdir(parents=True, exist_ok=False)
        check(shutil.disk_usage(root).free > sum(2*int(r['raw_samples'])*(1+int(r['channels'])) for r in rows)+300_000_000, 'Insufficient space')
        for name, buf in data.items():
            write(safe(root, name), buf)
        (root/'01_raw').mkdir(exist_ok=True)
        dump_csv(root/'01_raw/sources.csv', rows, FIELDS)
    else:
        for name, buf in data.items():
            check(safe(root, name).read_bytes() == buf, name)
    check(table(root/'01_raw/sources.csv') == [{k:r[k] for k in FIELDS} for r in rows], 'sources')
    if build:
        for folder in {safe(root/'01_raw', r['raw_path']).parent for r in rows}:
            folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(6) as pool:
        for n, _ in enumerate(pool.map(lambda r: audio(root,r,found,originals,events), rows),1):
            if n%2000 == 0:
                print(n, flush=True)
    splits = root/'06_splits'
    result = dict(mode=args.mode, raw=len(rows), clips=sum(bool(r['clip_path']) for r in rows),
                  train=len(table(splits/'train/train.csv')), validation=len(table(splits/'validation/validation.csv')),
                  test=len(table(splits/'test/reserved.csv')), sound_ids=len(table(root/'03_sound_bank/index.csv')))
    check(list(result.values())[1:] == ([15896,15895,3635,328,0,1266] if originals else [12671,12670,3570,328,0,1205]), result)
    if build:
        render(root)
        write(root/'08_reports/verification.json', json.dumps(dict(result,status='PASS',snapshot_sha256=DIGEST),indent=2).encode())
        root.rename(out)
    print('PASS', result)


if __name__ == '__main__':
    main()

