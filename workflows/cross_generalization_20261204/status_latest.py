from pathlib import Path
import json,sys,time
root=Path(__file__).resolve().parent
if len(sys.argv)>1:time.sleep(min(50.,max(0.,float(sys.argv[1]))))
for name in ['compat_xhand_cylinder','fixed_v7_xhand_cylinder','fixed_v7_xhand_56856','fixed_v7_xhand_15836']:
 p=root/name/'episode';result=p/'result.json'
 if result.exists():
  a=json.loads(result.read_text());b=a.get('physics',{})
  print(json.dumps(dict(case=name,complete=True,success=a.get('success'),controller_completed=a.get('controller_completed'),error=a.get('error'),wall_s=a.get('elapsed_s'),steps=b.get('steps'),geometry=b.get('geometry_passed'),actual_lift_m=b.get('hold_min_lift_m'))),flush=True)
 else:
  last={}
  if (p/'agent_trace.jsonl').exists():
   for line in (p/'agent_trace.jsonl').open():
    try:last=json.loads(line)
    except json.JSONDecodeError:pass
  progress={}
  if last.get('op')=='note':
   try:progress=json.loads(last['text'])
   except json.JSONDecodeError:pass
  print(json.dumps(dict(case=name,complete=False,phase=last.get('phase'),wall_s=last.get('elapsed_s'),progress=str(progress)[:220],waiting_for_initialization=not bool(last))),flush=True)
