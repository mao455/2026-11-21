from pathlib import Path
import sys,json,numpy as np,trimesh
ROOT=Path(__file__).parent;label=sys.argv[1];EP=ROOT/label/'episode'
scene=json.loads((EP/'scene.json').read_text());mesh=trimesh.load(scene['mesh'],force='mesh');mesh.vertices+=np.array(scene['initial_object_pose'][:3])
plan=None
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 's5_plan'in d:plan=d['s5_plan'];break
if plan is None:raise SystemExit('No plan yet')
tri=mesh.triangles;e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0];out=[]
for c in plan['candidates']:
 p=np.array(c['points']);inward=np.array(c['inward']);near,dist,_=trimesh.proximity.closest_point_naive(mesh,p);rays=[]
 for origin,direction in zip(p,inward):
  h=np.cross(direction,e2);a=np.einsum('ij,ij->i',e1,h);valid=abs(a)>1e-12;f=np.divide(1.,a,out=np.zeros_like(a),where=valid);sv=origin-tri[:,0];u=f*np.einsum('ij,ij->i',sv,h);qq=np.cross(sv,e1);v=f*(qq@direction);t=f*np.einsum('ij,ij->i',e2,qq);valid&=(u>=0)&(v>=0)&(u+v<=1)&(t>=0);rays.append(float(t[valid].min()*1000) if valid.any()else None)
 out.append(dict(candidate=c['meta'].get('candidate_id'),points_mm=(p*1000).tolist(),distance_mm=(dist*1000).tolist(),forward_ray_hit_mm=rays,scope='offline initial true mesh diagnostic only; not policy input or a physical contact certificate'))
(ROOT/(label+'_candidate_surface_audit.json')).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
