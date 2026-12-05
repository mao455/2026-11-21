from pathlib import Path
import sys,json,numpy as np,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from scipy.spatial.transform import Rotation
EP=ROOT/'v27_threefinger_cylinder/episode';s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot();plan=None;binding=None;last=None
for line in (EP/'agent_trace.jsonl').open():
 d=json.loads(line)
 if d.get('op')=='step':last=np.array(d['target_q'])
 if d.get('op')!='note':continue
 n=json.loads(d['text'])
 if 's5_plan'in n:plan=n['s5_plan']
 if 's12_candidate_command_binding'in n:binding=n['s12_candidate_command_binding']
 if 's11_close_begin'in n:begin=n['s11_close_begin']
 if 's5_closure_kinematic_stop'in n:stop=n['s5_closure_kinematic_stop'];break
c=next(c for c in plan['candidates']if c['meta']['candidate_id']==binding['candidate_id']);m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
info={k:np.array(v)if isinstance(v,list)else v for k,v in plan['info'].items()};checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
q=np.array(binding['planned_q']);points=np.array(begin['points']);inward=np.array(c['inward']);reference=s._s5_close_reference(robot,q,last);amount=np.array(stop['report']['requested_squeeze_m']);targets=points+amount[:,None]*inward
assert np.max(abs(robot.tips(q)[0]-points))<1e-8
limit=s.closure_translation_limit(robot,reference,targets);angle=s.closure_rotation_limit(robot,reference,targets);R=robot.tips(reference)[3][robot.palm_link][:3,:3]
rows=[]
def record(label,cur):
 p,n,_,poses=robot.tips(cur);ids=np.r_[robot.base_indices,robot.active_finger_indices];at=np.minimum(cur-robot.lo,robot.hi-cur)
 row=dict(label=label,error_m=np.linalg.norm(p-targets,axis=1).tolist(),translation_limit_m=limit,rotation_limit_rad=angle,actual_rotation_rad=float(Rotation.from_matrix(poses[robot.palm_link][:3,:3]@R.T).magnitude()),geometry=checker.check(cur,object_check=False),posture=robot.grasp_posture(cur),near_limits=[robot.names[i]for i in ids if at[i]<1e-5],q=cur.tolist());rows.append(row);print(json.dumps({k:v for k,v in row.items()if k not in ['q','posture','geometry']},default=str),flush=True)
base=s._solve_close_ik_bounded(robot,reference,targets);record('original_fixed_attitude',base)
trial=s._solve_close_ik_bounded(robot,reference,targets,translation_limit=limit,seed=base);record('translation',trial)
for label,seed in [('original_seed',reference),('translation_seed',trial),('last_command_seed',last)]:
 cur=s._solve_close_ik_bounded(robot,reference,targets,translation_limit=limit,rotation_limit=angle,seed=seed);record(label,cur)
final=s.solve_close_ik(robot,reference,targets);record('selected',final)
(ROOT/'closure_modules_v29.json').write_text(json.dumps(dict(scope='fixed public closure task; no native object data',reference=reference.tolist(),last=last.tolist(),points=points.tolist(),targets=targets.tolist(),rows=rows),indent=2))
