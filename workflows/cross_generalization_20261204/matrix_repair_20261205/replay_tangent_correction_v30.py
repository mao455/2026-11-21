from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
results={}
for label,case in json.loads((ROOT/'cartesian_compliance_v30.json').read_text())['cases'].items():
 ep=ROOT/label/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot();m=case['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
 info={k:np.asarray(v)if isinstance(v,list)else v for k,v in case['info'].items()};checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
 actual=np.array(case['actual_q']);cmd=np.array(case['command_q']);reference=s._s5_close_reference(robot,np.array(case['reference_q']),cmd)
 pc=robot.tips(cmd)[0];pa=robot.tips(actual)[0];normals=-np.array(case['inward']);error=pc-pa;error-=np.sum(error*normals,axis=1)[:,None]*normals
 sigma=np.array([r['position_uncertainty_m']for r in m['contact_regions']]);length=np.linalg.norm(error,axis=1);bounded=error*np.minimum(1.,sigma/np.maximum(length,1e-12))[:,None];rows=[]
 for fraction in [.25,.5,1.]:
  targets=pc+fraction*bounded;trial=s.solve_close_ik(robot,reference,targets);residual=np.linalg.norm(robot.tips(trial)[0]-targets,axis=1);geometry=checker.check(trial,object_check=False);posture=robot.grasp_posture(trial)
  row=dict(fraction=fraction,tangential_correction_m=(fraction*bounded).tolist(),target_error_m=residual.tolist(),geometry=geometry,posture=posture,passed=bool(residual.max()<=.0001 and geometry['passed'] and posture['passed']))
  if row['passed']:
   nodes,audit=s._s5_incremental_close_plan(robot,checker,actual,cmd,trial,n=60,cpu_deadline=180.)
   row.update(path=audit,path_nodes=len(nodes),passed=bool(audit['passed']))
  rows.append(row);print(label,'fraction',fraction,'error',residual.tolist(),'geometry',geometry['passed'],'path',row.get('path',{}).get('passed'),flush=True)
 results[label]=rows
(ROOT/'tangent_correction_replay_v30.json').write_text(json.dumps(dict(scope='offline public encoder-only Cartesian tangential compensation proposals; no command sent, no physical validation, no policy change yet',cases=results),indent=2))
