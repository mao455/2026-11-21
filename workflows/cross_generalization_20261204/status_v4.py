from pathlib import Path
import json,time,sys
root=Path(__file__).resolve().parent
if len(sys.argv)>1:time.sleep(float(sys.argv[1]))
for name in ['fixed_v4_xhand_56856','fixed_v4_xhand_15836']:
 r=root/name/'episode';p=r/'agent_trace.jsonl';notes={};last={}
 if (r/'result.json').exists():
  a=json.loads((r/'result.json').read_text());p=a['physics'];print(name,'RESULT',json.dumps(dict(completed=a['controller_completed'],error=a['error'],success=a['success'],elapsed_s=a['elapsed_s'],steps=p.get('steps'),geometry=p.get('geometry_passed'),hold=p.get('hold_physics_passed'),actual_lift=p.get('hold_min_lift_m'))));continue
 if p.exists():
  for line in p.open():
   try:a=json.loads(line)
   except:continue
   last=a
   if a['op']=='note':
    try:n=json.loads(a['text'])
    except:continue
    for k,v in n.items():notes[k]=(round(a['elapsed_s'],1),v)
  recent=sorted(notes.items(),key=lambda a:a[1][0])[-2:]
  print(name,'last',last.get('op'),last.get('phase'),[(k,t,str(v)[:220]) for k,(t,v) in recent])
 else:print(name,'queued')
 if (r/'first_failure.json').exists():
  a=json.loads((r/'first_failure.json').read_text());print('first_geometry_failure',a['step'],a['phase'],a['penetration'])
