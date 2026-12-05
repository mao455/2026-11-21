from pathlib import Path
import json
root=Path(__file__).resolve().parent
for p in sorted(root.glob('*/episode')):
 trace=p/'agent_trace.jsonl'
 if not trace.exists():continue
 events=[]
 for line in trace.open():
  try:events.append(json.loads(line))
  except ValueError:pass
 steps=[r for r in events if r.get('op')=='step'];notes=[]
 for r in events:
  if r.get('op')=='note':
   try:notes.append(json.loads(r['text']))
   except ValueError:pass
 print(p.parent.name,'events',len(events),'steps',sum(r['steps']for r in steps),'phase',steps[-1]['phase']if steps else None)
 for n in notes[-2:]:print({k:str(v)[:350]for k,v in n.items()})
 if (p/'result.json').exists():
  r=json.loads((p/'result.json').read_text());print('RESULT',{k:r.get(k)for k in ('success','failure_reasons','steps','host','metrics')})
 if (p/'controller.log').exists():
  log=(p/'controller.log').read_text()
  if log:print(log[-650:])
