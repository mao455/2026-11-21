import json
from pathlib import Path
root=Path(__file__).resolve().parent
for ep in sorted(root.glob('v1[4567]_*/episode')):
 row={'case':ep.parent.name}
 if (ep/'result.json').exists():
  r=json.loads((ep/'result.json').read_text());row.update({k:r.get(k)for k in ['success','error','elapsed_s','controller_completed']});row['physics']=r.get('physics',{}).get('geometry_passed');row['lift_mm']=1000*r.get('physics',{}).get('hold_min_lift_m',0.)
 else:
  step=0;phase=None;note=None;cpu=None
  if (ep/'agent_trace.jsonl').exists():
   for line in (ep/'agent_trace.jsonl').open():
    try:r=json.loads(line)
    except ValueError:continue
    if r.get('op')=='step':step+=r['steps'];phase=r['phase']
    if r.get('op')=='note':
     n=json.loads(r['text']);note=next(iter(n))
     if 'planning_progress'in n:cpu=n['planning_progress'].get('process_cpu_s')
  row.update(step=step,phase=phase,last_note=note,planning_cpu_s=cpu)
 print(json.dumps(row,ensure_ascii=False))
