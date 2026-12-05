from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source_v25'))
import strategy as s
EP=ROOT/'v23_threefinger_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 's5_plan'in d:plan=d['s5_plan'];break
c=plan['candidates'][0];m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()};checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
q=np.array(c['q']);points=np.array(c['points']);inward=np.array(c['inward'])
stop=json.loads((ROOT/'threefinger_preview_replay_v25.json').read_text())['rows'][0]['audit']['squeeze_stop']
amount=np.array(stop['squeeze_m']);targets=points+inward*amount[:,None];desired=robot.tips(q)[1]
travel=s.closure_translation_limit(robot,q,targets);span=np.linalg.norm(np.ptp(points,axis=0));angle=float(np.arctan2(travel,span))
rows=[]
for mode in ['original','translation','twist']:
 selected=np.r_[robot.base_indices[:6 if mode=='twist' else 3],robot.active_finger_indices]
 lo=robot.lo+1e-7;hi=robot.hi-1e-7;xyz=robot.base_indices[:3]
 limit=min(p['support_radius_m']for p in robot.selected_patches)if mode=='original'else travel
 lo[xyz]=np.maximum(lo[xyz],q[xyz]-limit);hi[xyz]=np.minimum(hi[xyz],q[xyz]+limit)
 if mode=='twist':
  rr=robot.base_indices[3:];lo[rr]=np.maximum(lo[rr],q[rr]-angle);hi[rr]=np.minimum(hi[rr],q[rr]+angle)
 def decode(x):
  cur=q.copy();cur[selected]=x;return cur
 def residual(x,collision=False):
  cur=decode(x);p,n,_,poses=robot.tips(cur)
  terms=[(p-targets).ravel()*1500,(n-desired).ravel(),(cur[selected]-q[selected])*.03]
  if collision:terms.append(checker.optimization_clearance(poses,object_check=False)*3000)
  return np.concatenate(terms)
 jac=[]
 for k in selected:
  dq=np.zeros_like(q);dq[k]=1e-6
  jac.append(((robot.tips(q+dq)[0]-robot.tips(q-dq)[0])/2e-6).ravel())
 jac=np.array(jac).T;u,ss,v=np.linalg.svd(jac,full_matrices=False)
 fit=s.least_squares(residual,np.clip(q[selected],lo[selected]+1e-7,hi[selected]-1e-7),bounds=(lo[selected],hi[selected]),max_nfev=45)
 result=decode(fit.x)
 if not checker.check(result,object_check=False)['passed']:
  fit=s.least_squares(lambda x:residual(x,True),fit.x,bounds=(lo[selected],hi[selected]),max_nfev=45,x_scale=np.r_[np.full(3,.01),np.full(len(selected)-3,.3)],diff_step=1e-4);result=decode(fit.x)
 report=s.closure_target_report(robot,result,points,inward,amount)
 row=dict(mode=mode,translation_bound_m=limit,rotation_bound_rad=angle if mode=='twist'else 0.,jacobian_singular_values=ss.tolist(),jacobian_rank=int(np.linalg.matrix_rank(jac,tol=1e-7)),reach=report,geometry=checker.check(result,object_check=False),posture=robot.grasp_posture(result),q=result.tolist(),base_delta=(result-q)[robot.base_indices].tolist(),active_joint_limit_margin=np.minimum(result-lo,hi-result)[robot.active_finger_indices].tolist())
 rows.append(row);print(json.dumps(row),flush=True)
(ROOT/'threefinger_twist_replay.json').write_text(json.dumps(dict(scope='public URDF/q offline numerical diagnostic; no physical success claim',candidate=m['candidate_id'],rows=rows),indent=2))
