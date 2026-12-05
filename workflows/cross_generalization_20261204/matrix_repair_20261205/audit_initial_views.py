from pathlib import Path
import json,sys,numpy as np,trimesh
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source_v24'))
import strategy as s
label=sys.argv[1];ep=ROOT/label/'episode'
s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description']
s.CAMERAS=tuple(s._ACTIVE_DESCRIPTION['fingereye_calibration']);robot=s.Robot()
steps=[];step=0;last_initial=0
for line in (ep/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='step':
  step+=r['steps']
  if r['phase'] in ('observe_descend','observe_settle'):last_initial=step
 elif r.get('op')=='note':
  d=json.loads(r['text'])
  if 'initial_rgb_active_view'in d:steps.append(d['initial_rgb_active_view']['step'])
  if 'initial_rgb_observation_result'in d:break
steps=[last_initial]+steps
obs={}
for line in (ep/'public_responses.jsonl').open():
 o=json.loads(line).get('observation',{})
 if o.get('step') in [0]+steps:obs[o['step']]=o
 if o.get('step',0)>max(steps):break
volume=s._S3_VOLUME(robot,s._ACTIVE_DESCRIPTION['fingereye_calibration'],s._S3_ESTIMATE(obs[0]))
rows=[]
for step in steps:
 report=volume.carve(obs[step],fuse=True)
 points=volume.points
 if points is None:continue
 center=points.mean(0);_,frames=volume.frames(obs[step]);rays=[];names=[]
 for name,frame in frames.items():
  ray=center-frame['camera'][:3,3];ray/=np.linalg.norm(ray);rays.append(ray);names.append(name)
 angles=np.degrees(np.arccos(np.clip(np.asarray(rays)@np.asarray(rays).T,-1,1)))
 rows.append(dict(step=step,map=report,height_quantiles_m=np.quantile(points[:,2],[0,.25,.5,.75,1]).tolist(),cameras=names,view_ray_angles_deg=angles.tolist()))
scene=json.loads((ep/'scene.json').read_text());mesh=trimesh.load(scene['mesh'],force='mesh')
pose=scene['initial_object_pose'];truth_step=None
for line in (ep/'steps.jsonl').open():
 r=json.loads(line)
 if r['step']>=steps[-1]:break
 pose=r['object_pose'];truth_step=r['step']
rot=Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix()
vertices=np.asarray(mesh.vertices)@rot.T+np.asarray(pose[:3])
out=dict(scope='OFFLINE DIAGNOSTIC: native mesh only measures perception error; never policy input',label=label,truth_step=truth_step,true_bounds_m=[vertices.min(0).tolist(),vertices.max(0).tolist()],views=rows)
(ROOT/(label+'_view_audit.json')).write_text(json.dumps(out,indent=2))
print(json.dumps(dict(label=label,true_bounds_m=out['true_bounds_m'],views=[dict(step=r['step'],height_quantiles_m=r['height_quantiles_m'],max_view_angle_deg=np.max(r['view_ray_angles_deg']))for r in rows])))
