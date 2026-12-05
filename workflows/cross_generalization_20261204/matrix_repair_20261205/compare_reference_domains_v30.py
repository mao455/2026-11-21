from pathlib import Path
import sys,json,numpy as np,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from trace_native_preservation import load_reference
old=load_reference(ROOT/'single_c559_strategy.py');out={}
for label in ['v27_xhand_cylinder','v27_xhand_15836']:
 ep=ROOT/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();plan=None;binding=None
 for line in (ep/'agent_trace.jsonl').open():
  d=json.loads(line)
  if d.get('op')!='note':continue
  n=json.loads(d['text'])
  if 's5_plan'in n:plan=n['s5_plan']
  if 's12_candidate_command_binding'in n:binding=n['s12_candidate_command_binding']
  if 's11_close_begin'in n:begin=n['s11_close_begin'];break
 c=max((c for c in plan['candidates']if binding['candidate_id'].startswith(c['meta']['candidate_id'])),key=lambda c:len(c['meta']['candidate_id']));m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
 q=np.array(binding['planned_q']);names=[robot.names[i]for i in robot.active_finger_indices];expected=old.NAMES[6:12]
 assert set(names)==set(expected),(label,names)
 robot.active_finger_indices=np.array([robot.names.index(name)for name in expected])
 points=robot.tips(q)[0];oq=old.solve_close_ik(robot,q,points);nq=s.solve_close_ik(robot,q,points)
 clamp=robot.active_finger_indices[3]
 out[label]=dict(current_selected_names=names,reference_selected_names=expected,ordering_equal=names==expected,
  reference_additional_lower_bound=dict(joint=robot.names[clamp],urdf_lower=float(robot.lo[clamp]),single_solver_lower=0.,current_task_q=float(q[clamp]),task_is_in_single_solver_domain=bool(q[clamp]>=0.)),
  zero_requested_motion_error_m=dict(single=np.linalg.norm(robot.tips(oq)[0]-points,axis=1).tolist(),cross=np.linalg.norm(robot.tips(nq)[0]-points,axis=1).tolist()),
  scope='cross-planned state and contact patches; outside the reference domain if the named clamp excludes q; NOT a preservation test')
 print(label,json.dumps(out[label]),flush=True)
robot=s.Robot();robot.select_pair(tuple(list(robot.catalog)[:2]));reference_robot=old.Robot(s._ACTIVE_DESCRIPTION['urdf_path']);reference_robot.configure_contacts(2)
assert tuple(robot.names)==tuple(old.NAMES)
assert np.max(abs(reference_robot.contact_points-robot.contact_points))<1e-10
assert np.max(abs(reference_robot.contact_normals-robot.contact_normals))<1e-10
q=np.asarray(old.PRIMITIVE['grasp_q']);goal_q=q.copy();goal_q[7]+=.005;goal_q[10]+=.005;goals=reference_robot.tips(goal_q)[0]
a=old.solve_close_ik(reference_robot,q,goals);b=s.solve_close_ik(robot,q,goals)
out['reference_domain_control']=dict(scope='same canonical URDF joint order, original contact frames and historical seed, targets from feasible finger-only FK; isolated IK, not whole policy or physics',
 fk_delta_m=float(np.max(abs(reference_robot.tips(q)[0]-robot.tips(q)[0]))),single_error_m=np.linalg.norm(reference_robot.tips(a)[0]-goals,axis=1).tolist(),cross_error_m=np.linalg.norm(robot.tips(b)[0]-goals,axis=1).tolist())
print(json.dumps(out['reference_domain_control']),flush=True)
(ROOT/'reference_domains_v30.json').write_text(json.dumps(dict(reference_commit='c559413a0e0',reference_sha256=hashlib.sha256((ROOT/'single_c559_strategy.py').read_bytes()).hexdigest(),cases=out),indent=2))
p=ROOT/'reference_closure_comparison_v29.json';previous=json.loads(p.read_text());previous['interpretation_warning']='Cross-planned inputs may violate the unchanged single solver named index-spread lower bound. This is not matched-domain preservation evidence; see reference_domains_v30.json. Do not infer legacy performance from these residuals.';p.write_text(json.dumps(previous,indent=2))
