"""Resumable two-worker collection with immutable trials and validated exports."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
from collections import Counter
import json,time,traceback,subprocess,csv,fcntl,os
import bounded_trial as t
R=t.ROOT;STATE=R/'bounded_collection_state.json';OLD=R/'source/FingerEyeLab/experiments/rax_dexbin_tinyobj'
lock=(R/'bounded_dispatch.lock').open('a+')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
rows=[];pending={h:[] for h in t.HANDS};active={};started=time.time();attempts=Counter()
for p in R.glob('runs/bounded_*/selection_result.json'):
 rows.append(json.loads(p.read_text()))
def counts():return Counter(r['hand'] for r in rows if r.get('success'))
def baseline(hand,idx):
 return dict(hand=hand,object_id='d107_cylinder_28' if hand=='wuji' else 'r14_cylinder',label='slender_cylinder',case_file=str(OLD/('mainline/fixtures/wuji_first/cylinder_28.json' if hand=='wuji' else 'mainline/fixtures/d106/cylinder_offset/case.json')),manifest=str(OLD/'mainline/fixtures/wuji_first/objects.json'),session=str(R/'runs'/f'bounded_{hand}_cylinder_b{idx:02d}'))
for h in t.HANDS:
 pending[h].append(baseline(h,0))
initial=json.loads((R/'convex_jobs_v2.json').read_text())
order=['181508','78128','699849','805600','781904','328629','83992','199784']
for identity in order:
 for h in t.HANDS:
  if h=='wuji' and identity in ['78128','199784']:continue
  j=dict(next(j for j in initial if j['hand']==h and j['object_id']==f'video_abc_{identity}'))
  j['session']=str(R/'runs'/f'bounded_{h}_{identity}_c00');pending[h].append(j)
# Reuse completed trials; interrupted trials retain their evidence and get a fresh directory.
done={r['session'] for r in rows}
for h in pending:pending[h]=[j for j in pending[h] if j['session'] not in done]
def fresh(job):
 j=dict(job);p=Path(j['session']);i=0
 while p.exists() or (R/'runs'/f'{p.name}.log').exists():
  i+=1;p=Path(job['session']+f'r{i:02d}')
 j['session']=str(p);return j
def choose(hand):
 if pending[hand]:return fresh(pending[hand].pop(0))
 good=[r for r in rows if r['hand']==hand and r.get('success')]
 if not good:return None
 native=[r for r in good if r['object_id'].startswith('video_abc_')]
 candidates=native if native else good
 use=Counter(r['object_id'] for r in good)
 base=min(candidates,key=lambda r:use[r['object_id']])
 attempts[hand]+=1;i=attempts[hand]
 job={k:base[k] for k in ['hand','object_id','label','case_file']}
 if 'manifest' in base:job['manifest']=base['manifest']
 job['session']=str(R/'runs'/f"bounded_{hand}_{base['object_id']}_repeat{i:02d}")
 return fresh(job)
def save(status):
 t.atomic(STATE,dict(status=status,workers=2,started=started,updated=time.time(),counts=dict(counts()),active=list(active.values()),pending=pending,results=rows))
 good=[r for r in rows if r.get('success')]
 t.EXPORT.mkdir(parents=True,exist_ok=True)
 t.atomic(t.EXPORT/'manifest.json',dict(status=status,target_per_hand=10,counts=dict(counts()),recording='independent live physics executions; repeated object cases are identified explicitly',videos=[{k:r.get(k) for k in ['hand','object_id','label','case_file','session','export_video','video_sha256','video_frames','video_duration_s','physics']} for r in good]))
 with (t.EXPORT/'manifest.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=['hand','object_id','label','video','source_run','minimum_hold_lift_mm','sha256']);writer.writeheader()
  for r in good:writer.writerow(dict(hand=r['hand'],object_id=r['object_id'],label=r['label'],video=Path(r['export_video']).name,source_run=r['session'],minimum_hold_lift_mm=r['physics']['hold_min_lift_m']*1000,sha256=r['video_sha256']))
with ThreadPoolExecutor(max_workers=2) as pool:
 while True:
  for hand in t.HANDS:
   if counts()[hand]>=10 or any(j['hand']==hand for j in active.values()):continue
   if sum(r['hand']==hand for r in rows)>=40:continue
   job=choose(hand)
   if job is not None:active[pool.submit(t.run,job)]=job
  save('running')
  if not active:break
  finished,_=wait(active,timeout=20,return_when=FIRST_COMPLETED)
  for f in finished:
   job=active.pop(f)
   try:row=f.result()
   except Exception as exc:
    row=dict(**job,success=False,exception=repr(exc),traceback=traceback.format_exc())
    p=Path(job['session']);p.mkdir(exist_ok=True);t.atomic(p/'selection_result.json',row)
   rows.append(row)
   print(json.dumps(dict(event='progress',counts=dict(counts()),completed=len(rows))),flush=True)
save('complete' if all(counts()[h]==10 for h in t.HANDS) else 'needs_candidates')
