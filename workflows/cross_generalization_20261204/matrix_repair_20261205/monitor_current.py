from pathlib import Path
import json,time,sys
root=Path(__file__).resolve().parent
if len(sys.argv)>1:time.sleep(min(50.,float(sys.argv[1])))
for p in sorted(root.glob('v32_*_process.json')):
 label=p.name.removesuffix('_process.json');ep=root/label/'episode';step=0;phase=None;last={};closures=[];corrections=[]
 trace=ep/'agent_trace.jsonl'
 if trace.exists():
  for line in trace.open():
   try:d=json.loads(line)
   except ValueError:continue
   if d.get('op')=='step':step+=d['steps'];phase=d['phase']
   if d.get('op')=='note':
    last=json.loads(d['text'])
    if 's11_close_begin'in last:closures.append(last['s11_close_begin']['step'])
    for key in ['s5_tangent_correction_proposal','s5_tangent_correction_stop','s5_tangent_correction_refused']:
     if key in last:
      v=last[key];corrections.append(dict(event=key,step=v.get('step'),reason=v.get('reason'),path=v.get('path',{}).get('passed'),reach=v.get('reach',{}).get('passed')))
 row=dict(label=label,elapsed_s=round(time.time()-json.loads(p.read_text())['start_unix'],1),steps=step,phase=phase,last_note=list(last)[:1],closures=closures,corrections=corrections)
 if (ep/'result.json').exists():
  result=json.loads((ep/'result.json').read_text());physics=result.get('physics')or{}
  row.update(success=result.get('success'),error=result.get('error'),geometry=physics.get('geometry_passed'),minimum_held_lift_m=physics.get('hold_min_lift_m'),failure=physics.get('failure'))
 print(json.dumps(row),flush=True)
