from pathlib import Path
import sys,json,time,resource
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(SOURCE))
import strategy as s
from kinematic_candidates import KinematicCandidateBank
resource.setrlimit(resource.RLIMIT_CPU,(180,185))
run=ROOT/'fixed_v7_xhand_15836/episode';ready=json.loads((run/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=ready['robot_description']
for line in (run/'agent_trace.jsonl').open():
 row=json.loads(line)
 if row['op']!='note':continue
 try:n=json.loads(row['text'])
 except ValueError:continue
 if 's5_plan' in n:plan=n['s5_plan']
for line in (run/'public_responses.jsonl').open():
 obs=json.loads(line).get('observation',{})
 if obs.get('step')==plan['step']:prior=np.array(obs['actual_q'])
info={k:np.asarray(v) if isinstance(v,list) else v for k,v in plan['info'].items()}
robot=s.Robot();checker=s.SelfAwareGeometry(robot,info)
robot.ik_checker=checker;robot.ik_contact_info=info;robot.ik_surface_info=None
bank=KinematicCandidateBank(robot,prior,checker)
rows=[c for c in plan['rejected'] if c.get('contact_fingers')==['left_hand_thumb_joint1','left_hand_index_spread_joint'] and str(c.get('candidate_id','')).startswith('1-direct')]
base=rows[0]
robot.select_pair(base['contact_fingers'],base['hand_contact_regions']);s.apply_contact_geometry(robot,base)
for h in [.6,.85]:
 for axis in [[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.]]:
  contacts=s._s12_rgb_contact_regions(info,axis,[h,h],[0.,0.])
  rows.append(dict(candidate_id=f'h{h}_axis{axis}',targets=[r['point_world_m'] for r in contacts],inward=(-np.array([r['outward_normal_world'] for r in contacts])).tolist(),contact_fingers=base['contact_fingers'],hand_contact_regions=base['hand_contact_regions']))
results=[]
for row in rows:
 if time.process_time()>150:break
 robot.select_pair(row['contact_fingers'],row['hand_contact_regions']);s.apply_contact_geometry(robot,base)
 goals=np.array(row['targets']);inward=np.array(row['inward']);score,hints=bank.rank(goals,inward)
 robot.ik_seed_hints=hints;robot.defer_finite_contact=False
 start=time.process_time();q,meta=s.solve_target_ik(robot,prior,goals,inward)
 passed=s._s12_endpoint_gate(robot,q,meta,checker,prior,False)
 result=dict(candidate_id=row['candidate_id'],passed=passed,cpu_s=time.process_time()-start,first_rejection=meta.get('first_rejection'),error_m=meta['per_finger_error_m'],normal_rad=meta['normal_error_rad'],table_clearance_m=meta['table_clearance_m'],q=q.tolist())
 results.append(result);print(json.dumps(result),flush=True)
 (ROOT/'probe_15836_seeds.json').write_text(json.dumps(results,indent=2))
 if passed:break
