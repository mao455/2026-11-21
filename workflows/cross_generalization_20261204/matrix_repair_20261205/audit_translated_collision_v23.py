from pathlib import Path
import json,sys,numpy as np,trimesh,fcl
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'source_v23'))
import strategy as s
from geometry import model,matrix
EP=ROOT/'v22_wuji_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 's5_plan'in d:plan=d['s5_plan'];break
info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()};cloud=info['collision_points'];occupied=cloud[:len(cloud)//8]+.0005
report=json.loads((ROOT/'translated_endpoint_v23.json').read_text());q=np.array(report['q']);poses=robot.fk(q)
scene=json.loads((EP/'scene.json').read_text());mesh=trimesh.load(scene['mesh'],force='mesh');native_pose=matrix(scene['initial_object_pose']);obj=fcl.CollisionObject(model(mesh),fcl.Transform(native_pose[:3,:3],native_pose[:3,3]))
rows=[]
for name in report['new_geometry']['object_collisions']:
 m=robot.surfaces[name];T=poses[name];hand=fcl.CollisionObject(model(m),fcl.Transform(T[:3,:3],T[:3,3]));world=m.vertices@T[:3,:3].T+T[:3,3]
 possible=occupied[np.all(occupied+.0005>=world.min(0),axis=1)&np.all(occupied-.0005<=world.max(0),axis=1)]
 hits=[]
 for point in possible:
  box=fcl.CollisionObject(fcl.Box(.001,.001,.001),fcl.Transform(point))
  if fcl.collide(hand,box,fcl.CollisionRequest(),fcl.CollisionResult()):hits.append(point.tolist())
 rows.append(dict(link=name,public_convex_collision=True,native_initial_mesh_collision=bool(fcl.collide(hand,obj,fcl.CollisionRequest(),fcl.CollisionResult())),native_mesh_surface_distance_m=float(fcl.distance(hand,obj,fcl.DistanceRequest(),fcl.DistanceResult())),occupied_voxel_collision_count=len(hits),occupied_voxel_hits=hits[:12]))
out=dict(scope='offline collision diagnosis only; native mesh/pose never enters policy',rows=rows);(ROOT/'translated_collision_audit_v23.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
