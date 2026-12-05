from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from closure_task import tangent_tracking_proposal,solve_bounded_task_correction
from motor_feedback import pad_hold_stability
out={}
for label in ['v27_xhand_cylinder','v27_xhand_box','v27_xhand_56856','v27_xhand_15836','v27_wuji_box','v27_wuji_56856','v27_threefinger_box','v28_wuji_cylinder','v28_wuji_15836']:
 ep=ROOT/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();last=None;step=0;plan=None;binding=None;samples=None
 for line in (ep/'agent_trace.jsonl').open():
  d=json.loads(line)
  if d.get('op')=='step':
   if d['phase']=='s5_proof':break
   step+=d['steps'];last=np.asarray(d['target_q']);continue
  if d.get('op')!='note':continue
  n=json.loads(d['text'])
  if 's5_plan'in n:plan=n['s5_plan']
  if 's12_candidate_command_binding'in n:binding=n['s12_candidate_command_binding']
  if 's11_close_begin'in n:begin=n['s11_close_begin']
  if 's11_servo_audit'in n:samples=n['s11_servo_audit']['samples']
 observation=None
 for line in (ep/'public_responses.jsonl').open():
  d=json.loads(line).get('observation',{})
  if d.get('step')==step:observation=d
 assert observation is not None and samples is not None
 c=max((c for c in plan['candidates']if binding['candidate_id'].startswith(c['meta']['candidate_id'])),key=lambda c:len(c['meta']['candidate_id']));m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
 info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()};checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
 actual=np.asarray(observation['actual_q']);window=pad_hold_stability(robot,samples,last,observation)
 assert window['available'],(label,step,window)
 pc,_,_,cp=robot.tips(last);pa,_,_,ap=robot.tips(actual);cp=cp[robot.palm_link];ap=ap[robot.palm_link]
 aligned=(pa-ap[:3,3])@ap[:3,:3]@cp[:3,:3].T+cp[:3,3]
 proposed,task=tangent_tracking_proposal(begin['points'],pc,aligned,c['inward'],[p['support_radius_m']for p in robot.selected_patches],[r['position_uncertainty_m']for r in m['contact_regions']],window['stable'])
 row=dict(step=step,window=window,task=task,command_sent=False)
 if any(task['active']):
  reference=s._s5_close_reference(robot,np.array(binding['planned_q']),last)
  q,reach=solve_bounded_task_correction(robot,reference,pc,proposed,s.close_ik);row['reach']=reach
  if q is not None:
   nodes,path=s._s5_incremental_close_plan(robot,checker,actual,last,q,n=60,cpu_deadline=180.)
   row.update(path=path,path_nodes=len(nodes),target_q=q.tolist())
 out[label]=row
 print(label,json.dumps({k:v for k,v in row.items()if k not in ['path','target_q']}),'path_passed',row.get('path',{}).get('passed'),flush=True)
(ROOT/'tangent_regressions_v32.json').write_text(json.dumps(dict(scope='exact fixed-command public pre-proof encoder window, runtime tangential module and complete original path gate; no physical command sent',cases=out),indent=2))
