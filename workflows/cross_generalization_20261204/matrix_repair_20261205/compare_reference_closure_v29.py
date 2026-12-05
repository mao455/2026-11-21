from pathlib import Path
import json,sys,numpy as np,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from trace_native_preservation import load_reference
old=load_reference(ROOT/'single_c559_strategy.py')
out={}
for label in ['v27_xhand_cylinder','v27_xhand_15836']:
 ep=ROOT/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();events=[];last=None
 for line in (ep/'agent_trace.jsonl').open():
  d=json.loads(line)
  if d.get('op')=='step':last=np.array(d['target_q'])
  if d.get('op')!='note':continue
  n=json.loads(d['text'])
  if 's5_plan'in n:plan=n['s5_plan']
  if 's12_candidate_command_binding'in n:binding=n['s12_candidate_command_binding']
  if 's11_close_begin'in n:
   begin=n['s11_close_begin'];c=max((c for c in plan['candidates']if binding['candidate_id'].startswith(c['meta']['candidate_id'])),key=lambda c:len(c['meta']['candidate_id']));m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
   q=np.array(binding['planned_q']);points=np.array(begin['points']);inward=np.array(c['inward']);assert np.max(abs(robot.tips(q)[0]-points))<1e-8
   checker=s.SelfAwareGeometry(robot,{k:np.array(v)if isinstance(v,list)else v for k,v in plan['info'].items()});robot.ik_checker=checker
  if 's5_closure_action'in n:
   v=n['s5_closure_action'];amount=np.array(v['squeeze_m']);targets=points+amount[:,None]*inward;reference=s._s5_close_reference(robot,q,last)
   oq=old.solve_close_ik(robot,reference,targets);nq=s.solve_close_ik(robot,reference,targets)
   row=dict(step=v['step'],squeeze_m=amount.tolist(),single=s.closure_target_report(robot,oq,points,inward,amount),cross=s.closure_target_report(robot,nq,points,inward,amount),pad_difference_m=np.linalg.norm(robot.tips(oq)[0]-robot.tips(nq)[0],axis=1).tolist())
   events.append(row)
 out[label]=events
 print(label,'samples',len(events),'single_max_error',max(max(v['single']['target_error_m'])for v in events),'cross_max_error',max(max(v['cross']['target_error_m'])for v in events),flush=True)
(ROOT/'reference_closure_comparison_v29.json').write_text(json.dumps(dict(scope='unchanged single-hand closure function vs shared closure function on IDENTICAL public URDF FK, contact points, q reference and requested pad targets; not a full-policy or physical reference run',reference_commit='c559413a0e0',reference_sha256=hashlib.sha256((ROOT/'single_c559_strategy.py').read_bytes()).hexdigest(),cases=out),indent=2))
