from pathlib import Path
import json,time,subprocess
p=Path(__file__).resolve().parent;s=json.loads((p/'state.json').read_text())
print('time',time.strftime('%H:%M:%S'),'status',s['status'],'successes',s['counts'],'three_finger',s['preferred_counts'])
for label,job in s['active'].items():
 f=Path(job['session'])/'episode/agent_trace.jsonl';r={}
 if f.exists():
  with f.open('rb') as h:h.seek(max(0,f.stat().st_size-40000));lines=h.read().splitlines()
  for line in reversed(lines):
   try:r=json.loads(line);break
   except Exception:pass
 print(label,'age_s',round(time.time()-job.get('started_unix',time.time())),str({k:r.get(k) for k in ('elapsed_s','op','phase','text') if r.get(k) is not None})[:500])
print('attempts',len(s['attempts']))
for a in s['attempts'][-3:]:
 print('RESULT',a['hand'],a['object_id'],a['success'],a.get('three_finger_verified'),str(a.get('error') or a.get('physics',{}).get('failure'))[:180],a.get('video'))
print(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader'],text=True).strip())
m={a.split(':')[0]:int(a.split()[1]) for a in Path('/proc/meminfo').read_text().splitlines()};print('RAM available MiB',m['MemAvailable']//1024,'swap used MiB',(m['SwapTotal']-m['SwapFree'])//1024)
