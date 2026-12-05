from pathlib import Path
from collections import Counter
import json,time
ROOT=Path(__file__).resolve().parent
for p in sorted(ROOT.glob('*_process.json')):
 label=p.name.removesuffix('_process.json');process=json.loads(p.read_text());ep=ROOT/label/'episode'
 row=dict(label=label,wall_s=round(time.time()-process['start_unix'],1))
 result=ep/'result.json'
 if result.exists():
  d=json.loads(result.read_text());ph=d.get('physics',{})
  row.update(success=d.get('success'),error=d.get('error'),elapsed_s=d.get('elapsed_s'),geometry=ph.get('geometry_passed'),first_invalid_step=ph.get('first_invalid_step'),lift_mm=1000*ph.get('hold_min_lift_m',0),steps=ph.get('steps'))
 else:
  f=ep/'agent_trace.jsonl';steps=0;phase=None;notes=[]
  if f.exists():
   for line in f.open():
    try:d=json.loads(line)
    except ValueError:continue
    if d.get('op')=='step':steps+=d['steps'];phase=d['phase']
    elif d.get('op')=='note':
     try:note=json.loads(d['text'])
     except ValueError:continue
     note={k:v for k,v in note.items() if k not in ('s9_io_audit','initial_rgb_observation_plan')}
     if not note:continue
     notes.append({k: {key:val for key,val in v.items() if key not in ('info','q','candidates','proposals','rejected','prior','actual_q','target_q','cloud','collision_points')} if isinstance(v,dict) else v for k,v in note.items()})
  row.update(steps=steps,phase=phase,last_notes=[{k:{key:v[key] for key in ('stage','process_cpu_s','event','reason','passed','cpu_s','first_rejection','actual_grasps') if key in v} if isinstance(v,dict) else str(v)[:100] for k,v in note.items()} for note in notes[-2:]])
 print(json.dumps(row,ensure_ascii=False)[:4000])
