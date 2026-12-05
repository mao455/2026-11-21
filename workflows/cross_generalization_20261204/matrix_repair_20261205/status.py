from pathlib import Path
import json,collections
root=Path(__file__).resolve().parent
for output in sorted(root.glob('v[0-9][0-9]_*')):
 if not output.is_dir():continue
 ep=output/'episode';trace=ep/'agent_trace.jsonl';step=0;phase=None;last={};closures=[]
 if trace.exists():
  for line in trace.open():
   try:r=json.loads(line)
   except json.JSONDecodeError:continue
   if r.get('op')=='step':step+=r['steps'];phase=r['phase']
   elif r.get('op')=='note':
    last=json.loads(r['text'])
    if 's11_close_begin'in last:closures.append(last['s11_close_begin']['step'])
 receipt=root/(output.name+'_receipt.json')
 result=dict(label=output.name,step=step,phase=phase,closures=closures,last_note=next(iter(last),None),finished=receipt.exists())
 if receipt.exists():result['receipt']=json.loads(receipt.read_text())
 if (ep/'result.json').exists():
  terminal=json.loads((ep/'result.json').read_text());physics=terminal.get('physics') or {}
  result['result']={k:terminal.get(k) for k in ('success','controller_completed','error')}
  result['result'].update({k:physics.get(k) for k in ('hold_min_lift_m','geometry_passed','failure')})
 print(json.dumps(result,ensure_ascii=False))
