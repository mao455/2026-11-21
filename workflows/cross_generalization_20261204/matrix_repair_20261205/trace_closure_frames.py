"""Compare same public encoder samples in task and palm coordinates."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'source_v33'))
from hand_description import HandDescription
names=sys.argv[1:] or ['v32_threefinger_cylinder','v32_wuji_15836','v32_xhand_15836','v27_threefinger_box','v27_wuji_box']
report=[]
for name in names:
 ep=ROOT/name/'episode';initial=json.loads((ep/'public/initial.json').read_text());d=initial['robot_description']
 hand=HandDescription(d['urdf_path'],joint_names=d['joint_names'],base_joint_names=d['base_joint_names'])
 obs={}
 for line in (ep/'public_responses.jsonl').open():
  r=json.loads(line).get('observation',{})
  if 'actual_q'in r:obs[r['step']]=r
 notes=[]
 for line in (ep/'agent_trace.jsonl').open():
  r=json.loads(line)
  if r.get('op')=='note':notes.append(json.loads(r['text']))
 patches=None;command=None;events=[];last_step=None
 def tips(q):
  poses=hand.fk(q);palm=poses[d['palm_link']]
  p=np.array([poses[x['link']][:3,:3]@x['point_m']+poses[x['link']][:3,3] for x in patches])
  normal=np.array([poses[x['link']][:3,:3]@x['outward_normal']for x in patches])
  return p,normal,palm
 for n in notes:
  if 's12_candidate_command_binding'in n:patches=n['s12_candidate_command_binding']['selected_patches']
  if 's11_close_begin'in n:command=np.array(n['s11_close_begin']['last_command']);last_step=n['s11_close_begin']['step']
  if 's11_probe_tracking' in n:
   x=n['s11_probe_tracking'];step=x['step'];actual=np.array(x['actual_q']);cmd=np.array(x['target_q'])
   p,normal,cp=tips(cmd);m,_,ap=tips(actual)
   m=(m-ap[:3,3])@ap[:3,:3]@cp[:3,:3].T+cp[:3,3]
   error=p-m;en=np.sum(error*normal,axis=1);et=error-en[:,None]*normal
   events.append(dict(step=step,fingers=[x['finger']for x in patches],error_m=np.linalg.norm(error,axis=1).tolist(),normal_error_m=en.tolist(),tangent_error_m=np.linalg.norm(et,axis=1).tolist(),patches=patches if not events else None))
  if 's5_closure_response'in n and events:
   r=n['s5_closure_response'];motors=r['features']['motor']['fingers']
   if events[-1]['step']==r['step']:
    events[-1].update(closure_round=r['round'],states=[motors[f]['evidence_state']for f in events[-1]['fingers']])
 row=dict(episode=name,rows=events);report.append(row)
 print(name)
 for e in events:
  if max(e['error_m'])>.0003:print(e['step'],'normal_mm',np.round(np.array(e['normal_error_m'])*1000,3).tolist(),'tangent_mm',np.round(np.array(e['tangent_error_m'])*1000,3).tolist(),e.get('states'))
(ROOT/'closure_frames_v32.json').write_text(json.dumps(report,indent=2)+'\n')
