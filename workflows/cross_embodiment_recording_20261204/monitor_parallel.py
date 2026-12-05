from pathlib import Path
import json,time,subprocess
r=Path(__file__).resolve().parent
s=json.loads((r/'parallel_collection_state.json').read_text())
print('STATUS',s['status'],'accepted',s['counts'],'completed',len(s['results']),'elapsed_min',round((time.time()-s['started'])/60,1))
for j in s['active']:
 p=Path(j['session'])/'episode';trace=p/'agent_trace.jsonl';last=None
 if trace.exists():
  with trace.open('rb') as f:
   f.seek(max(0,trace.stat().st_size-200000));lines=f.read().splitlines()
  for line in lines[-20:]:
   try:
    d=json.loads(line)
    if d.get('op')=='note':
     n=json.loads(d['text']);last=(round(d['elapsed_s']),list(n)[:2])
   except:pass
 print(Path(j['session']).name,last)
for p in r.glob('runs/*/episode/result.json'):
 if 'smoke' in str(p) or 'parallel_' in str(p):continue
 d=json.loads(p.read_text())
 print('old_result',p.parent.parent.name,d.get('success'))
print(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip())
