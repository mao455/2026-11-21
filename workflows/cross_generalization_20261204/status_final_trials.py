from pathlib import Path
import json,time,sys
if len(sys.argv)>1:time.sleep(min(50.,float(sys.argv[1])))
for case in ['fixed_v8_xhand_56856','fixed_v8_xhand_cylinder','fixed_v9_xhand_15836','fixed_v10_xhand_56856']:
 d=Path(__file__).resolve().parent/case/'episode';p=d/'result.json'
 superseded=d.parent.parent/(case+'_superseded.json')
 if superseded.exists():print(json.dumps(dict(case=case,status='superseded_before_completion',scored=False)));continue
 if p.exists():
  r=json.loads(p.read_text());ph=r.get('physics',{});print(json.dumps(dict(case=case,complete=True,success=r['success'],error=r['error'],elapsed_s=r['elapsed_s'],steps=r['requested_control_steps'],actual_lift_m=ph.get('hold_min_lift_m'),geometry=ph.get('geometry_passed'))));continue
 p=d/'agent_trace.jsonl';lines=p.read_text().splitlines() if p.exists() else []
 if not lines:print(json.dumps(dict(case=case,status='waiting_or_startup')));continue
 row=json.loads(lines[-1]);steps=0;last=[]
 for line in lines:
  try:a=json.loads(line)
  except ValueError:continue
  if a['op']=='step':steps+=a['steps']
  if a['op']=='note':
   try:n=json.loads(a['text'])
   except ValueError:continue
   for k in ['local_rgb_repair','s5_vision_block','s5_done','s5_decision','s5_grasp_result']:
    if k in n:last.append((k,{key:value for key,value in n[k].items() if key in ['passed','cpu_s','reason','status','actual_grasps']}))
 print(json.dumps(dict(case=case,elapsed_s=row['elapsed_s'],steps=steps,op=row['op'],last=str(row.get('phase',row.get('text')))[:180],decisions=last[-3:])))
