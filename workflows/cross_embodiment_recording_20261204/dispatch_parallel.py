"""Four real simulation workers, normal audit, ten accepted videos per hand."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter
from pathlib import Path
import json,time,traceback
import parallel_trial as trial
R=trial.ROOT
STATE=R/'parallel_collection_state.json'
JOBS=json.loads((R/'convex_jobs_v2.json').read_text())
rows=[];active={};pending={h:[] for h in trial.HANDS};serial=Counter();variants=Counter();started=time.time()
for j in JOBS:
 j=dict(j);j['session']=str(R/'runs'/f"parallel_{j['hand']}_{j['object_id']}_v00")
 pending[j['hand']].append(j)
# Start both hand models immediately, with two independent objects each.
def counts():return Counter(r['hand'] for r in rows if r.get('success'))
def save(status):
 trial.atomic(STATE,dict(status=status,workers=4,started=started,updated=time.time(),counts=dict(counts()),active=list(active.values()),pending=pending,results=rows))
def variant(hand):
 good=[r for r in rows if r.get('success') and r['hand']==hand]
 if not good:return None
 # Cycle across successful object identities, keeping new physical executions distinct.
 unique={r['object_id']:r for r in reversed(good)}
 obj=min(unique,key=lambda k:variants[(hand,k)])
 base=unique[obj];variants[(hand,obj)]+=1;i=variants[(hand,obj)]
 original=next(j for j in JOBS if j['hand']==hand and j['object_id']==obj)
 case=json.loads(Path(original['case_file']).read_text())
 offsets=[(.0004,0,.035),(-.0004,0,-.035),(0,.0004,.07),(0,-.0004,-.07),(.0003,.0003,.1),(-.0003,-.0003,-.1),(.0006,-.0002,.05),(-.0006,.0002,-.05),(.0002,-.0006,.12),(0,0,.15)]
 dx,dy,yaw=offsets[(i-1)%len(offsets)]
 case['dx']+=dx;case['dy']+=dy;case['yaw']+=yaw;case['noise_seed']=17000+i
 target=R/'parallel_cases'/f'{hand}_{obj}_v{i:02d}.json';target.parent.mkdir(exist_ok=True)
 trial.atomic(target,case)
 return dict(hand=hand,object_id=obj,label=base['label'],case_file=str(target),session=str(R/'runs'/f'parallel_{hand}_{obj}_v{i:02d}'))
save('running')
with ThreadPoolExecutor(max_workers=4) as pool:
 while True:
  c=counts()
  for hand in trial.HANDS:
   n=sum(j['hand']==hand for j in active.values())
   while n<2 and c[hand]+n<10:
    if pending[hand]:job=pending[hand].pop(0)
    elif serial[hand]<40:job=variant(hand)
    else:job=None
    if job is None:break
    serial[hand]+=1;active[pool.submit(trial.run,job)]=job;n+=1
  save('running')
  if not active:break
  done,_=wait(active,timeout=20,return_when=FIRST_COMPLETED)
  for f in done:
   job=active.pop(f)
   try:row=f.result()
   except Exception as exc:
    row=dict(**job,success=False,exception=repr(exc),traceback=traceback.format_exc())
    trial.atomic(Path(job['session'])/'dispatch_exception.json',row)
   rows.append(row)
   print(json.dumps(dict(event='progress',counts=dict(counts()),completed=len(rows))),flush=True)
save('complete' if all(counts()[h]>=10 for h in trial.HANDS) else 'needs_candidates')
