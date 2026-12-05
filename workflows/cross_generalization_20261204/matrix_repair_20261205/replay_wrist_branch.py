from pathlib import Path
import json,sys,numpy as np,time
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'source_v26'))
import strategy as s
EP=ROOT/'v23_threefinger_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 's5_plan'in d:plan=d['s5_plan'];break
for line in (EP/'public_responses.jsonl').open():
 o=json.loads(line).get('observation',{})
 if o.get('step')==plan['step']:initial=np.array(o['actual_q']);break
c=plan['candidates'][0];m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()};checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
q=np.array(c['q']);b=robot.base_indices[3:];alt=q.copy();alt[b]=[q[b[0]]+np.pi,np.pi-q[b[1]],q[b[2]]+np.pi];alt[b]=(alt[b]+np.pi)%(2*np.pi)-np.pi
rows=[]
for label,target in [('original',q),('equivalent',alt)]:
 if np.any(target<robot.lo)or np.any(target>robot.hi):
  rows.append(dict(label=label,within_limits=False));continue
 points,normals,_,poses=robot.tips(target);p0,n0,_,poses0=robot.tips(q)
 robot.surface_search_start_cpu=time.process_time();robot.candidate_cpu_budget_s=60.
 acts=s.stage3_approach(robot,target,points,np.array(c['inward']),initial)
 acts=s._s3_retime_approach(acts,initial);acts=[node for node in acts if node[2]not in ('close','probe_hold')]
 audit=s._s12_path_gate(robot,checker,initial,acts)
 row=dict(label=label,q=target.tolist(),within_limits=True,angular_delta=(target-initial)[b].tolist(),pad_error=float(np.linalg.norm(points-p0,axis=1).max()),normal_error=float(np.linalg.norm(normals-n0,axis=1).max()),palm_pose_error=float(abs(poses[robot.palm_link]-poses0[robot.palm_link]).max()),steps=sum(n for _,n,_ in acts),orientation_steps=sum(n for _,n,phase in acts if phase=='orient'),path=audit)
 rows.append(row);print(json.dumps(row),flush=True)
(ROOT/'wrist_branch_replay.json').write_text(json.dumps(dict(scope='Public q/URDF complete approach path replay; no physics or success claim',rows=rows),indent=2))
