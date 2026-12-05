from pathlib import Path
from collections import Counter
import json,hashlib
ROOT=Path(__file__).resolve().parent
SHA='61a36b4b56c9480d17c396b0f5cdc08f03c42a9b5395745e777599a27602d221'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def analyze(ep):
 notes=[];phases=Counter();step=0;rejects=Counter();attempts=[];last_phase=None
 for line in (ep/'agent_trace.jsonl').open():
  try:r=json.loads(line)
  except ValueError:continue
  if r.get('op')=='step':step+=r['steps'];phases[r['phase']]+=r['steps'];last_phase=r['phase']
  if r.get('op')!='note':continue
  try:note=json.loads(r['text'])
  except ValueError:continue
  for k,v in note.items():
   if not isinstance(v,dict):continue
   if k=='s11_finger_selection':
    for c in v.get('rejected',[]):rejects[c.get('first_rejection','unspecified')]+=1
    attempts.append(dict(cpu_s=v.get('planning_cpu_s'),selected=v.get('selected'),candidates=[{key:c.get(key) for key in ('candidate_id','contact_fingers','contact_target_method','height_fraction')} for c in v.get('candidates',[])]))
   if k in ('s5_final','s13_recovery','local_rgb_repair','s5_lift_response','s5_close_feedback','initial_rgb_observation_result'):
    if v.get('event')=='legal_command_seed':continue
    notes.append(dict(step=step,wall_s=r.get('elapsed_s'),event=k,data=v))
 result_path=ep/'result.json'
 result=json.loads(result_path.read_text()) if result_path.exists() else None
 return dict(episode=str(ep),trace_sha256=sha(ep/'agent_trace.jsonl'),result_sha256=sha(result_path) if result else None,result=result,requested_physics_steps=step,phase_steps=dict(phases),last_commanded_phase=last_phase,candidate_rejections=dict(rejects),searches=attempts,events=notes)
records={}
for ep in sorted(ROOT.glob('*/episode')):
 if (ep/'result.json').exists():records[ep.parent.name]=analyze(ep)
report=dict(scope='Same frozen v13 strategy; autonomous RGB/encoder planning with each hand URDF; no command replays or per-hand policy changes. One fixed initial scene per object, not a success-rate estimate.',strategy_sha256=SHA,sources=json.loads((ROOT/'sources.json').read_text()),trials=records)
(ROOT/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
for label,d in records.items():
 r=d['result'];p=r.get('physics',{})
 print(json.dumps(dict(label=label,success=r.get('success'),elapsed_s=r.get('elapsed_s'),geometry=p.get('geometry_passed'),lift_mm=1000*p.get('hold_min_lift_m',0),rejections=d['candidate_rejections'],last_events=d['events'][-3:]),ensure_ascii=False)[:6000])
