from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter
import json,time,csv,fcntl,traceback
import rerecord_trial as t
R=t.ROOT;STATE=R/'fast_collection_state.json'
lease=(R/'fast_collection.lock').open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
while not (R/'rerecord_pilot_results.json').exists():time.sleep(5)
pilots=json.loads((R/'rerecord_pilot_results.json').read_text())
if not all(r.get('success') for r in pilots):
 t.atomic(STATE,dict(status='pilot_failed',results=pilots));raise SystemExit('Recording pilot failed; inspect physics before collecting')
rows=[]
for p in R.glob('runs/*/selection_result.json'):
 d=json.loads(p.read_text())
 if d.get('success') and d.get('export_video') and Path(d['export_video']).exists():rows.append(d)
active={};pending={h:[] for h in t.HANDS};started=time.time();variant_index=Counter()
for j in json.loads((R/'convex_jobs_v2.json').read_text()):
 j=dict(j);j.update(controller=str(R/'rerecord_controllers'/f"{j['hand']}_commands.py"),session=str(R/'runs'/f"fast_{j['hand']}_{j['object_id']}_a00"),recording_method='fresh physical command re-execution from an open pregrasp state')
 pending[j['hand']].append(j)
def counts():return Counter(r['hand'] for r in rows if r.get('success'))
def pick(hand):
 if pending[hand]:return pending[hand].pop(0)
 good=[r for r in rows if r.get('success') and r['hand']==hand and r.get('controller')]
 native=[r for r in good if r['object_id'].startswith('video_abc_')]
 choices=native or good
 if not choices:return None
 unique={r['object_id']:r for r in reversed(choices)}
 obj=min(unique,key=lambda o:sum(r.get('success') and r['hand']==hand and r['object_id']==o for r in rows))
 base=unique[obj];variant_index[(hand,obj)]+=1;i=variant_index[(hand,obj)]
 case=json.loads(Path(base['case_file']).read_text())
 # Modest pose variations give independent physical trials; every result is rescored.
 offsets=[(.00015,0,.025),(-.00015,0,-.025),(0,.00015,.05),(0,-.00015,-.05),(.0001,.0001,.075),(-.0001,-.0001,-.075),(0,0,0)]
 dx,dy,yaw=offsets[(i-1)%len(offsets)];case['dx']+=dx;case['dy']+=dy;case['yaw']+=yaw;case['noise_seed']=28000+i
 cp=R/'rerecord_cases'/f'{hand}_{obj}_variant{i:02d}.json';t.atomic(cp,case)
 j={k:base[k] for k in ['hand','object_id','label','controller','recording_method']}
 if 'manifest' in base:j['manifest']=base['manifest']
 j.update(case_file=str(cp),session=str(R/'runs'/f'fast_{hand}_{obj}_variant{i:02d}'));return j
def save(status):
 good=[r for r in rows if r.get('success')]
 t.atomic(STATE,dict(status=status,workers=2,started=started,updated=time.time(),counts=dict(counts()),active=list(active.values()),pending=pending,results=rows))
 t.atomic(t.EXPORT/'manifest.json',dict(status=status,target_per_hand=10,counts=dict(counts()),method='Physical recordings; command re-execution starts from a validated open pregrasp pose, with fresh object dynamics and unchanged success/collision evaluation. It is not a new closed-loop planning benchmark.',videos=[{k:r.get(k) for k in ['hand','object_id','label','case_file','session','export_video','video_sha256','video_frames','video_duration_s','recording_method','physics']} for r in good]))
 with (t.EXPORT/'manifest.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['hand','object_id','video','source_run','method','minimum_hold_lift_mm','sha256']);w.writeheader()
  for r in good:w.writerow(dict(hand=r['hand'],object_id=r['object_id'],video=Path(r['export_video']).name,source_run=r['session'],method=r.get('recording_method','fresh closed-loop perception, planning and execution'),minimum_hold_lift_mm=r['physics']['hold_min_lift_m']*1000,sha256=r['video_sha256']))
with ThreadPoolExecutor(max_workers=2) as pool:
 while True:
  for h in t.HANDS:
   if counts()[h]>=10 or any(j['hand']==h for j in active.values()):continue
   if sum(r['hand']==h for r in rows)>=40:continue
   j=pick(h)
   if j is not None:active[pool.submit(t.run,j)]=j
  save('running')
  if not active:break
  done,_=wait(active,timeout=20,return_when=FIRST_COMPLETED)
  for f in done:
   j=active.pop(f)
   try:row=f.result()
   except Exception as exc:
    row=dict(**j,success=False,exception=repr(exc),traceback=traceback.format_exc());p=Path(j['session']);p.mkdir(exist_ok=True);t.atomic(p/'selection_result.json',row)
   rows.append(row);print(json.dumps(dict(event='progress',counts=dict(counts()),completed=len(rows))),flush=True)
save('complete' if all(counts()[h]==10 for h in t.HANDS) else 'needs_candidates')
