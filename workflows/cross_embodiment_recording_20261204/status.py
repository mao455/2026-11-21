from pathlib import Path
import json
root=Path(__file__).resolve().parent
for p in sorted((root/'runs').iterdir()):
 if not p.is_dir():continue
 receipt=p/'budget_receipt.json';result=p/'episode/result.json'
 try:state=json.loads(receipt.read_text()).get('status') if receipt.exists() else 'preparing'
 except Exception:state='updating'
 print(p.name,state)
 if result.exists():
  d=json.loads(result.read_text());x=d.get('physics',{});print(dict(success=d.get('success'),error=d.get('error'),geometry=x.get('geometry_passed'),hold=x.get('hold_duration_s'),lift_mm=round(x.get('hold_min_lift_m',0)*1000,3)))
 elif (p/'episode/agent_trace.jsonl').exists():
  lines=(p/'episode/agent_trace.jsonl').read_text().splitlines()
  if lines:
   try:d=json.loads(lines[-1]);print({k:d.get(k) for k in ['elapsed_s','op','phase','text'] if k in d})
   except Exception:pass
print('queue log',(root/'queue_pilot.log').read_text()[-1200:])
