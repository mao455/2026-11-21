from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
out={}
for label in ['v28_wuji_15836','v27_xhand_15836']:
 ep=ROOT/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();plan=None;binding=None;last=None;closing=False
 for line in (ep/'agent_trace.jsonl').open():
  d=json.loads(line)
  if d.get('op')=='step':
   if closing and d['phase']=='s5_proof':break
   last=np.asarray(d['target_q']);continue
  if d.get('op')!='note':continue
  n=json.loads(d['text'])
  if 's5_plan'in n:plan=n['s5_plan']
  if 's12_candidate_command_binding'in n:binding=n['s12_candidate_command_binding']
  if 's11_close_begin'in n:begin=n['s11_close_begin'];closing=True
 c=max((c for c in plan['candidates']if binding['candidate_id'].startswith(c['meta']['candidate_id'])),key=lambda c:len(c['meta']['candidate_id']));m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
 with (ep/'steps.jsonl').open()as f:
  for line in f:
   row=json.loads(line)
   if row['phase']=='s5_proof':actual=np.array(row['actual_q']);cmd=np.array(row['target_q']);step=row['step'];break
 commanded=robot.tips(cmd)[0];measured=robot.tips(actual)[0];normals=-np.asarray(c['inward']);rows=[]
 for k,finger in enumerate(robot.finger_names):
  ids=robot.description.finger_joint_indices[finger];J=np.zeros((3,len(ids)))
  for j,index in enumerate(ids):
   a=actual.copy();b=actual.copy();a[index]+=1e-6;b[index]-=1e-6
   J[:,j]=(robot.tips(a)[0][k]-robot.tips(b)[0][k])/2e-6
  n=normals[k];C=J@J.T;normal_compliance=float(n@C@n);projector=np.eye(3)-np.outer(n,n)
  predicted=projector@C@n/normal_compliance
  displacement=measured[k]-commanded[k];normal_deflection=float(n@displacement);tangent=projector@displacement
  rows.append(dict(finger=finger,commanded_point_m=commanded[k].tolist(),actual_point_m=measured[k].tolist(),normal_deflection_m=normal_deflection,tangential_deflection_m=tangent.tolist(),tangent_to_normal_deflection_ratio=float(np.linalg.norm(tangent)/max(abs(normal_deflection),1e-12)),unit_equal_joint_stiffness_tangent_coupling=predicted.tolist(),unit_equal_joint_stiffness_coupling_ratio=float(np.linalg.norm(predicted)),jacobian=J.tolist(),joint_names=[robot.names[i]for i in ids]))
 out[label]=dict(step=step,candidate=m['candidate_id'],rows=rows,actual_q=actual.tolist(),command_q=cmd.tolist(),reference_q=binding['planned_q'],meta=m,info=plan['info'],points=begin['points'],inward=c['inward'])
 print(label,json.dumps(rows),flush=True)
(ROOT/'cartesian_compliance_v30.json').write_text(json.dumps(dict(scope='public measured FK vs command at beginning of proof; J J^T shows geometry-only coupling under equal isotropic joint stiffness, NOT a force estimate or calibrated compliance',cases=out),indent=2))
