"""Snapshot frozen inputs without modifying any V2 paths."""
from source import *
def inventory():
    files=[V2/p for p in (
        'manifests/source_allocation.csv','manifests/lineage_r2.csv','manifests/train/real_full.csv',
        'manifests/catalogue.csv','manifests/legacy17_eval.csv','agents/01/r4/manifest.csv',
        'audit/reserve_overlay.csv','agents/02/graph_nodes.csv','agents/02/graph_edges.csv',
        'agents/02/phase_checks.csv','agents/02/offset_risk_edges.csv','agents/02/aliases.csv',
        'agents/02/r4/file_screen.csv','agents/02/pcm_checked.csv','audit/train_r3.csv',
        'release/train_guard/relations_full.csv','src/residual.py','src/recheck.py','agents/02/offset_check.py',
        'agents/02/graphbase.py','src/signals.py','src/paths_v2.py','config/sources_r1.json')]
    files+=[P/'work_v11/features.npy',P/'05_features/transient.npz',P/'04_metadata/recordings.csv',
        M/'final_labels.csv',M/'events.csv',M/'quality_labels.csv',V/'06_splits/train/train.csv']
    for d in ['manifests/streams','manifests/benchmark','release/eval_offline']:
        files.extend(f for f in (V2/d).rglob('*') if f.is_file() and '__pycache__' not in f.parts)
    return [dict(path=p.relative_to(BASE).as_posix(),size=str(p.stat().st_size),sha256=sha(p))for p in sorted(files)]
def snapshot():
    if shutil.disk_usage(OUT).free<2*1024**3:raise RuntimeError('Insufficient space')
    signed=read(EVAL/'CONTENTS.csv')
    assert len(signed)==1714 and all(sha(EVAL/r['path'])==r['sha256']for r in signed)
    lock=inventory()
    pin=OUT/'input_lock.csv'
    write(pin,lock)
    assert sha(pin)=='386b81e62d9f167737c7f41293fe253ce97572175bfb8f3688f09af4611236a2','Frozen V2.0 inputs changed'
    role=read(EVAL/'evidence.csv')
    assert len(role)==1682 and len(read(EVAL/'manifests/benchmark/trials.csv'))==49672
    assert vals(role,'pcm4')==vals(read(EVAL/'inputs.csv'),'pcm4')==vals(read(V2/'manifests/benchmark/inputs.csv'),'pcm4')
    assert vals(role,'pcm4')<=vals(NON,'pcm4')
    write(AUD/'protected_internal.csv',[dict(audio_id=i,role=O[i]['role'] if i in O else 'label_dependency',used_in_catalogue=int(i in ACTIVE),basis_center=G[i]['basis_center'],**{k:S[i][k] for k in ('sound_id','anchor_id','source_group_id','split_group','source_risk','prefix','raw_sha256','pcm_sha256','clip_sha256')})for i in sorted(PROTECTED)])
    write(AUD/'protected_catalogue.csv',[{k:r[k]for k in ('audio_id','partition','domain','parent_id','origin_id','raw_file_sha256','wav_sha256','pcm_full','pcm4')}for r in NON])
    target=REL/'eval_offline'
    assert not target.exists()
    shutil.copytree(EVAL,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    res=dict(protected=len(PROTECTED),active=len(ACTIVE),input_locks=len(lock),overlay=len(HELD),catalogue=len(NON),eval_inputs=len(role),eval_partitions=Counter(r['partition'] for r in role),tests=len(read(EVAL/'manifests/benchmark/trials.csv')),eval_files=len([p for p in target.rglob('*')if p.is_file()]))
    save(AUD/'freeze.json',res)
    print(res)
if __name__=='__main__':snapshot()
