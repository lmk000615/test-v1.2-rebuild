"""Package full v1.2 event waveforms and raw sources. The two views are never added together."""
from source import *
from decide import Components
def copy(p,d,h):
    d.parent.mkdir(parents=True,exist_ok=True)
    if not d.exists():shutil.copyfile(p,d)
    assert d.is_file() and not d.is_symlink() and sha(d)==h,d
def main():
    chosen={r['audio_id']for r in read(AUD/'disposition.csv')if r['decision']=='keep'}
    assert chosen<=POOL and set(CORE)<=chosen
    qc=ix(V2/'agents/02/r4/file_screen.csv')
    old=ix(V2/'audit/train_r3.csv')
    meta=ix(M/'quality_labels.csv')
    info=ix(AUD/'waves.csv')
    ann=group(read(M/'events.csv'),'audio_id')
    shared=[r for r in read(V2/'agents/02/pcm_checked.csv') if {r['a'],r['b']}<=chosen]
    alias=vals(read(V2/'agents/02/aliases.csv'),'risk_plus')
    write(TRAIN/'shared_segments.csv',shared)
    conflict={i for r in shared if r['sid_a']!=r['sid_b'] for i in (r['a'],r['b'])}
    base=Components(chosen);batch=Components(chosen)
    for u in (base,batch):
        u.link(S,'source_risk');u.link(O,'comp');u.link(D,'r2')
    batch.link(S,'prefix');batch.link(O,'batch');batch.link(D,'batch')
    # Independent physical triggers are not known. Do not discard files that share a recording batch.
    warnings=defaultdict(set);severe=defaultdict(set)
    for i in sorted(chosen):
        r=S[i];g=G[i]
        if i in CORE:continue
        if r['any_conflict']=='1':warnings[i].add('source_has_multiple_historical_sids')
        if r['source_risk'] in alias:warnings[i].add('legacy_negative_alias_in_group')
        if r['held_reason']:warnings[i].update(r['held_reason'].split('|'))
        if i in qc:
            if qc[i]['prior_quality_veto']:warnings[i].update(qc[i]['prior_quality_veto'].split('|'))
            if qc[i]['closure_veto']:warnings[i].add('old_source_veto')
        if i in conflict:severe[i].add('shared_samples_different_sid')
        if g['prior_case'] or g['prior_sid_watch']=='1' or g['prior_pair_watch']=='1':severe[i].add('prior_dispute')
        if r['history_alias']:severe[i].add('prior_label_alias')
        if 'prior_drop' in warnings[i]:severe[i].add('prior_rejection')
        if i in old and old[i]['r3_pass']=='0' and old[i]['change_reason'] not in ('no same-SID qualifying partner','insufficient acoustic support or competing explanation'):severe[i].add('acoustic_objection')
    records=[];events=[];links=[]
    for j,i in enumerate(sorted(chosen),1):
        r=S[i];g=G[i];lab=L[i];grade=r['grade'];a=r['anchor_id']
        if grade=='B':
            assert a in chosen and S[a]['grade']=='A' and S[a]['sound_id']==r['sound_id']
            if severe[a]:severe[i].add('anchor_needs_review')
            if warnings[a]:warnings[i].add('anchor_flag')
        start=int(r['clip_start']);end=int(r['clip_end']);size=end-start
        spans=[]
        for e in ann[i]:
            assert e['eligible_interval']=='1'
            left=int(e['start_sample'])-start;right=int(e['end_sample_exclusive'])-start
            assert 0<=left<right<=size
            spans.append([left,right])
            events.append(dict(audio_id=i,event_id=e['event_id'],raw_start=start+left,raw_stop=start+right,clip_start=left,clip_stop=right,occurrences=e['occurrences'],sr=16000))
        lo=min(x for x,y in spans);hi=max(y for x,y in spans)
        mid=max(0,(size-64000)//2)
        view='center_ok' if mid<=lo and hi<=mid+64000 else 'shift_ok' if hi-lo<=64000 else 'long_only'
        opt=max(0,min(size-64000,(lo+hi-64000)//2)) if view!='long_only' else ''
        if i in CORE:assert int(CORE[i]['full4'])==int(view=='center_ok')
        if i in AB:assert int(r['full4'])==int(view=='center_ok')
        path='audio/'+i+'.wav';rawpath='original/'+i+'.wav'
        copy(clip(i),TRAIN/path,r['clip_sha256'])
        copy(raw(i),TRAIN/rawpath,r['raw_sha256'])
        usage='core_pairs' if i in CORE else 'review_required' if severe[i] else ('direct_candidate' if grade=='A' else 'propagated_candidate')
        rec=dict(audio_id=i,partition='train',sound_id=r['sound_id'],grade=grade,usage=usage,path=path,raw_path=rawpath,
            seconds=size/16000,samples=size,sample_rate=16000,raw_samples=lab['raw_samples'],raw_channels=lab['channels'],start_in_raw=start,stop_in_raw=end,
            spans=json.dumps(spans,separators=(',',':')),four_second_view=view,optional_start=opt,
            label_reference=a,cluster_center=g['basis_center'],held_center=g['basis_held'],annotation_basis=g['grade_reason'],source_group_id=r['source_group_id'],
            split_group=r['split_group'],source_risk=r['source_risk'],prefix=r['prefix'],component=base.key(i),batch=batch.key(i),
            v2_reviewed=int(i in CORE),v2_cue=CORE.get(i,{}).get('cue',''),v2_hearing=CORE.get(i,{}).get('lead_evidence',''),
            historical_review=r['direct_review'],prior_complete_listen=r['heard_full'],old_role=r['prior_role'],
            warnings=joined(warnings[i]),review_reason=joined(severe[i]),old_acoustic_note=old.get(i,{}).get('change_reason',''),
            speech_proxy=meta[i]['speech'],historical_source_multi_sid=r['any_conflict'],device=r['device'],mic=r['mic'],distance=r['distance'],room=r['room'],appliance=r['appliance'],
            source_version='v1.2',origin_clip=r['clip_path'],origin_raw=lab['raw_path'],raw_sha256=r['raw_sha256'],raw_pcm_sha256=r['pcm_sha256'],
            clip_sha256=r['clip_sha256'],pcm_full=info[i]['pcm_full'],pcm4=info[i]['pcm4'],permission='internal_project_only',human_gold=0,verified_trigger=0)
        records.append(rec)
        if grade=='B':
            links.append(dict(audio_id=i,reference=a,sound_id=r['sound_id'],same_component=int(base.key(i)==base.key(a)),same_batch=int(batch.key(i)==batch.key(a)),usage=usage,warnings=rec['warnings'],review_reason=rec['review_reason'],evidence='propagated_not_gold'))
        if j%750==0:print('copied',j,flush=True)
    write(TRAIN/'train.csv',records)
    write(TRAIN/'events.csv',events)
    write(TRAIN/'label_links.csv',links)
    write(TRAIN/'label_review.csv',[r for r in records if r['usage']=='review_required'])
    guard=V2/'release/train_guard/relations_full.csv'
    copy(guard,TRAIN/'core_relations.csv',sha(guard))
    # These are indices only. Keep the evaluation kit, including every split and trial, byte-identical.
    parts=group(read(EVAL/'evidence.csv'),'partition')
    for name,keys in [('validation',['calibration','development']),('test',['real_eval']),('diagnostics',sorted(set(parts)-{'calibration','development','real_eval'}))]:
        write(REL/'indices'/(name+'.csv'),[r for k in keys for r in parts[k]])
    sid_stats=[]
    for sid,g in sorted(group(records,'sound_id').items()):
        sid_stats.append(dict(sound_id=sid,files=len(g),A=sum(r['grade']=='A'for r in g),B=sum(r['grade']=='B'for r in g),C=sum(r['grade']=='C'for r in g),component=len(vals(g,'component')),batch=len(vals(g,'batch')),has_review=sum(bool(r['review_reason'])for r in g),microphones=len(vals(g,'mic')),seconds=round(sum(r['seconds']for r in g),6)))
    write(TRAIN/'sid_counts.csv',sid_stats)
    masks=read(guard)
    summary=dict(version='V2.1',inputs=len(records),events=len(events),raw_seconds=sum(int(r['raw_samples'])for r in records)/16000,seconds=sum(r['samples']for r in records)/16000,full_pcm=len(vals(records,'pcm_full')),raw_files=len(vals(records,'raw_sha256')),sids=len(sid_stats),batches=len(vals(records,'batch')),components=len(vals(records,'component')),links=len(links),review_required=len([r for r in records if r['usage']=='review_required']),known_shared_pairs=len(shared),known_different_sid_pairs=sum(r['sid_a']!=r['sid_b']for r in shared),core_relations=Counter(r['relation']for r in masks),grades=Counter(r['grade']for r in records),by_use=Counter(r['usage']for r in records),input_views=Counter(r['four_second_view']for r in records),source_multi_sid=sum(r['historical_source_multi_sid']=='1'for r in records),shot_capacity={k:{str(j):sum(r[k]>j for r in sid_stats)for j in (1,2,3,5)}for k in ('files','batch')},human_gold=0)
    save(TRAIN/'summary.json',summary)
    print(summary)
if __name__=='__main__':main()
