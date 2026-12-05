import sys,json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
SRC=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj');sys.path.insert(0,str(SRC));import strategy as s
ROOT=Path(__file__).parent;EP=ROOT.parent/'urdf_audit_20261205/v17_wuji_15836/episode'
scene=json.loads((EP/'scene.json').read_text());mesh=trimesh.load(scene['mesh'],force='mesh')
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
notes=[];step=0;binding=None;plan=None;begin=None;probes=[]
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='step':step+=r['steps']
 if r.get('op')!='note':continue
 d=json.loads(r['text'])
 if 's5_plan'in d and plan is None:plan=d['s5_plan']
 if 's12_candidate_command_binding'in d and binding is None:binding=d['s12_candidate_command_binding']
 if 's11_close_begin'in d and begin is None:begin=d['s11_close_begin'];begin['trace_step']=step
 if 's11_probe_tracking'in d and step<12000:probes.append(d['s11_probe_tracking'])
 if 's5_closure_kinematic_stop'in d:stop=d['s5_closure_kinematic_stop'];break
patches=binding['selected_patches'];robot.select_pair([p['finger']for p in patches]);robot.contact_points=np.array([p['point_m']for p in patches]);robot.contact_normals=np.array([p['outward_normal']for p in patches]);robot.selected_patches=patches
points=np.array(begin['points']);inward=np.array(begin['inward']) if 'inward'in begin else -np.array(binding['task_quality']['nominal']['outward_normals'])
steps_needed={begin['trace_step']-1,*[p['step']-1 for p in probes]};physical={}
for line in (EP/'steps.jsonl').open():
 r=json.loads(line)
 if r['step']in steps_needed:physical[r['step']]=r
 if len(physical)==len(steps_needed):break
out=dict(mesh_local_bounds_mm=(mesh.bounds*1000).tolist(),begin=begin,probes=[],policy_input_warning='True mesh and poses used exclusively in this offline diagnostic, never passed to the policy')
for public_step,p,q in [(begin['trace_step'],points,None)]+[(r['step'],robot.tips(np.array(r['actual_q']))[0],r['target_q'])for r in probes]:
 native=physical[public_step-1];pose=np.array(native['object_pose']);rot=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();world=mesh.copy();world.vertices=mesh.vertices@rot.T+pose[:3]
 near,dist,_=trimesh.proximity.closest_point_naive(world,p)
 tri=world.triangles;e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0];rays=[]
 for origin,direction in zip(p,inward):
  h=np.cross(direction,e2);a=np.einsum('ij,ij->i',e1,h);valid=abs(a)>1e-12;f=np.divide(1.,a,out=np.zeros_like(a),where=valid);sv=origin-tri[:,0];u=f*np.einsum('ij,ij->i',sv,h);qq=np.cross(sv,e1);v=f*(qq@direction);t=f*np.einsum('ij,ij->i',e2,qq);valid&=(u>=0)&(v>=0)&(u+v<=1)&(t>=0);rays.append(float(t[valid].min()*1000) if valid.any()else None)
 out['probes'].append(dict(step=public_step,points_mm=(p*1000).tolist(),native_top_mm=float(world.bounds[1,2]*1000),nearest_surface_mm=(near*1000).tolist(),distance_mm=(dist*1000).tolist(),forward_ray_hit_mm=rays,command_error_mm=None if q is None else(np.linalg.norm(robot.tips(q)[0]-p,axis=1)*1000).tolist()))
(ROOT/'surface_audit_v17.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='begin'},indent=2));print('begin keys',begin.keys());print('candidates',[(c['meta'].get('planner_candidate_id'),c['meta']['task_quality']['robust']['minimum_task_margin'])for c in plan['candidates']])
(ROOT/'replay_inputs_v17.json').write_text(json.dumps(dict(plan=plan,binding=binding,begin=begin,probes=probes,stop=stop)))
