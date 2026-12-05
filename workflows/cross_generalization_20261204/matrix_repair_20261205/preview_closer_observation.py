from pathlib import Path
import json,sys,numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'source_v23'))
import strategy as s
EP=ROOT/'v22_wuji_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot();s.CAMERAS=tuple(s._ACTIVE_DESCRIPTION['fingereye_calibration'])
plan=None;observation_plan=None
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 'initial_rgb_observation_plan'in d:observation_plan=d['initial_rgb_observation_plan']
  if 's5_plan'in d:plan=d['s5_plan'];break
obs={}
for line in (EP/'public_responses.jsonl').open():
 o=json.loads(line).get('observation',{})
 if o.get('step') in [0,plan['step']]:obs[o['step']]=o
 if o.get('step',0)>plan['step']:break
info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()}
checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
volume=s._S3_VOLUME(robot,s._ACTIVE_DESCRIPTION['fingereye_calibration'],s._S3_ESTIMATE(obs[0]))
q=np.array(observation_plan['selected']['q']);start=np.array(obs[plan['step']]['actual_q']);q=np.clip(q,robot.lo+1e-7,robot.hi-1e-7);start=np.clip(start,robot.lo+1e-7,robot.hi-1e-7)
low=float(robot.vertices(robot.fk(q))[:,2].min());floor=float(info['collision_points'][:,2].max())+.003
descent=min(.02,max(0.,low-floor));target=q.copy();target[robot.base_indices[2]]-=descent
nodes=s.smooth_segment(start,target,s._s3_steps(target-start,minimum=24),'observe_closer_preview');audit=s._s12_path_gate(robot,checker,start,nodes)
points=info['collision_points'][::max(1,len(info['collision_points'])//200)]
views={}
for label,qq in [('original',q),('closer',target)]:
 poses=robot.fk(qq);vv=[]
 for name,c in volume.calibration.items():
  camera=poses[c['camera_link']];uv,dist,valid=volume.project(name,points,camera)
  vv.append(dict(name=name,frustum_fraction=float(valid.mean()),distance_m=float(np.median(dist))))
 views[label]=vv
out=dict(scope='public RGB/URDF view-path preview only; no new images or physics acquired',maximum_descent_m=.02,actual_descent_m=descent,required_minimum_world_z_m=floor,proposed_minimum_world_z_m=float(robot.vertices(robot.fk(target))[:,2].min()),path=audit,views=views,target=target.tolist())
(ROOT/'closer_observation_preview.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
