"""Offline replay of authored finger pieces; never imported by the policy."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import trimesh,fcl
from scipy.spatial import ConvexHull,HalfspaceIntersection
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source_v32';sys.path.insert(0,str(SRC))
from hand_description import HandDescription
from geometry import matrix,model
EP=ROOT/'v32_threefinger_cylinder/episode'
scene=json.loads((EP/'scene.json').read_text());d=scene['robot_description']
hand=HandDescription(d['urdf_path'],joint_names=d['joint_names'],base_joint_names=d['base_joint_names'])
body_names=json.loads((EP/'all_hand_object_contact_manifest.json').read_text())['body_pose_names']
parent={child:(par,kind) for par,child,_,_,kind,_ in hand.joints}
link='Empty_Link11';zero=hand.fk(np.zeros(len(d['joint_names'])))
def body_for(name):
 while name not in body_names:
  par,kind=parent[name]
  assert kind=='fixed',(name,kind)
  name=par
 return name
pieces=[]
for entry in hand.collision_meshes:
 if body_for(entry['link'])!=link:continue
 mesh=trimesh.load(entry['path'],force='mesh',process=True)
 mesh.apply_scale(entry['scale']);mesh.apply_transform(entry['origin'])
 mesh.apply_transform(np.linalg.inv(zero[link])@zero[entry['link']])
 pieces.append((entry['link'],mesh,model(mesh)))
obj=trimesh.load(scene['mesh'],force='mesh',process=True)
planes=ConvexHull(obj.vertices).equations;center=obj.center_mass
cache={}
def eroded_model(tolerance):
 key=float(tolerance)
 if key not in cache:
  p=planes.copy();p[:,3]+=tolerance
  eroded=trimesh.convex.convex_hull(HalfspaceIntersection(p,center).intersections)
  cache[key]=model(eroded)
 return cache[key]
rows=[]
for line in (EP/'steps.jsonl').open():
 rec=json.loads(line)
 if rec['step'] not in [9900,9952,9953,9954,10020,11000]:continue
 ht=matrix(rec['body_poses'][body_names.index(link)]);ot=matrix(rec['object_pose'])
 row={'step':rec['step'],'phase':rec['phase'],'recorded_intrusion':link in rec['penetration']['hand_object_intrusion_links'],'pieces':[]}
 for name,mesh,bvh in pieces:
  vertices=mesh.vertices@ht[:3,:3].T+ht[:3,3]
  local=(vertices-ot[:3,3])@ot[:3,:3]
  depth=-np.max(local@planes[:,:3].T+planes[:,3],axis=1)
  h=fcl.CollisionObject(bvh,fcl.Transform(ht[:3,:3],ht[:3,3]))
  def hit(t):
   solid=fcl.CollisionObject(eroded_model(t),fcl.Transform(ot[:3,:3],ot[:3,3]))
   result=fcl.CollisionResult();collision=bool(fcl.collide(h,solid,fcl.CollisionRequest(),result))
   return collision or bool(np.any(depth>t))
  original=hit(.0005)
  lo,hi=0.,.003
  capped=hit(hi)
  if hit(lo) and not capped:
   while hi-lo>1e-7:
    mid=(hi+lo)/2
    if hit(mid):lo=mid
    else:hi=mid
  elif not hit(lo):lo=hi=0.
  row['pieces'].append(dict(link=name,mesh_vertices=len(mesh.vertices),authored_intrusion_at_original_tolerance=original,interior_erosion_depth_interval_m=[lo,hi] if not capped else None,max_vertex_interior_depth_m=float(depth.max()),deepest_vertex_world_m=vertices[int(depth.argmax())].tolist()))
 row['reproduced']=any(p['authored_intrusion_at_original_tolerance'] for p in row['pieces'])==row['recorded_intrusion']
 row['native_min_separation_m']=min(rec['contacts'][link]['separations_m'])
 rows.append(row)
 print('step',row['step'],'match',row['reproduced'],'pieces',[(p['link'],p['interior_erosion_depth_interval_m']) for p in row['pieces']],flush=True)
report=dict(scope='OFFLINE ONLY; authored URDF fixed descendants in recorded native body frame; interior erosion depth, NOT PhysX contact separation or a contact force measurement',episode=str(EP),source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
(ROOT/'selected_intrusion_v32.json').write_text(json.dumps(report,indent=2)+'\n')
assert all(r['reproduced'] for r in rows)
