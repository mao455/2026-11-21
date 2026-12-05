from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'source_v23'))
import strategy as s
EP=ROOT/'v23_wuji_15836/episode';s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot();plan=None;last=None
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='step':last=np.array(r['target_q'])
 if r.get('op')!='note':continue
 d=json.loads(r['text'])
 if 's5_plan'in d and plan is None:plan=d['s5_plan']
 if 's5_closure_kinematic_stop'in d:stop=d['s5_closure_kinematic_stop'];break
c=plan['candidates'][0];m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()};checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
points=np.array(c['points']);inward=np.array(c['inward']);amount=np.array(stop['report']['requested_squeeze_m']);reference=s._s5_close_reference(robot,np.array(c['q']),last);targets=points+inward*amount[:,None]
original=s.least_squares;selected=np.r_[robot.base_indices[:3],robot.active_finger_indices];results=[]
for mode in ['original','probe_bounded_wrist']:
 calls=[]
 def solve(fun,x0,*args,**kwargs):
  if mode=='probe_bounded_wrist':
   low,high=kwargs['bounds'];travel=float(np.linalg.norm(targets-robot.tips(reference)[0],axis=1).max());low[:3]=np.maximum(robot.lo[selected[:3]]+1e-7,reference[selected[:3]]-travel);high[:3]=np.minimum(robot.hi[selected[:3]]-1e-7,reference[selected[:3]]+travel)
  if not calls and mode!='original':
   lo,hi=kwargs['bounds'];x0=np.clip(last[selected],lo+1e-7,hi-1e-7)
  calls.append(True)
  if mode=='accurate_warm':kwargs.update(max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-10,x_scale=np.r_[np.full(3,.01),np.full(len(selected)-3,.3)])
  return original(fun,x0,*args,**kwargs)
 s.least_squares=solve
 q=s.solve_close_ik(robot,reference,targets);report=s.closure_target_report(robot,q,points,inward,amount)
 row=dict(mode=mode,reach=report,geometry=checker.check(q,object_check=False),q=q.tolist(),calls=len(calls));results.append(row);print(json.dumps(row),flush=True)
s.least_squares=original
(ROOT/'close_wrist_replay_v23.json').write_text(json.dumps(dict(scope='public q/URDF CPU replay; no physics or success claim',stop=stop,last_command=last.tolist(),results=results),indent=2))
