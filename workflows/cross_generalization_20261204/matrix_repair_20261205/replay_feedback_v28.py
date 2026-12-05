from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from motor_feedback import pad_hold_stability
out={}
for label in ['wuji_15836','threefinger_15836']:
 ep=ROOT/('v27_'+label)/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();notes=[];last=None;stop_last=None
 for line in (ep/'agent_trace.jsonl').open():
  d=json.loads(line)
  if d.get('op')=='step':last=np.array(d['target_q'])
  if d.get('op')!='note':continue
  n=json.loads(d['text']);notes.append(n)
  if 's5_plan'in n:plan=n['s5_plan']
  if 's5_closure_geometry_stop'in n:stop=n['s5_closure_geometry_stop'];stop_last=last.copy()
 c=plan['candidates'][0];m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
 samples=next(n['s11_servo_audit']['samples'] for n in notes if 's11_servo_audit'in n)
 exposures={};states={}
 for line in (ep/'public_responses.jsonl').open():
  o=json.loads(line).get('observation',{});
  if 'step'in o:states[o['step']]=o
  im=o.get('image_state',{});
  if 'step'in im:exposures[im['step']]=im
 rows=[];target=None
 for n in notes:
  if 's5_closure_action'in n:target=np.array(n['s5_closure_action']['target_q'])
  if 's5_closure_response'in n:
   v=n['s5_closure_response'];f=v['features'];end=f.get('step_after',v['step'])
   if f.get('visual_evidence_reused_for_state_only'):end=v['step']
   terminal=(states if end==v['step'] else exposures)[end]
   result=pad_hold_stability(robot,samples,target,terminal)
   rows.append(dict(step=v['step'],old_settled=[x['settled']for x in f['motor']['fingers'].values()],window=result))
 out[label]=dict(windows=rows)
 if stop_last is not None:
  checker=s.SelfAwareGeometry(robot,{k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()})
  rejection=stop['audit']['first_rejection'];actual=np.array(states[stop['step']]['actual_q']);node=(np.array(rejection['commanded_q']),rejection['steps'],rejection['phase'])
  fixed,audit=s._s5_close_connection(robot,checker,actual,stop_last,node,idle_links=s._s5_unused_links(robot))
  out[label]['retime']=dict(original_steps=node[1],new_steps=fixed[1],audit=audit)
print(json.dumps(out,indent=2));(ROOT/'feedback_replay_v28.json').write_text(json.dumps(out,indent=2))
