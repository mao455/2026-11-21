"""Offline evaluator-only surface-distance diagnostic. Never policy input."""
from pathlib import Path
import json,sys,importlib.util
import numpy as np,trimesh
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reference',root/'single_before_cross/strategy.py')
m=importlib.util.module_from_spec(spec);sys.modules['reference']=m;spec.loader.exec_module(m)
case=sys.argv[1];ep=root/('single_on_same_host_'+case)/'episode'
ready=json.loads((ep/'public/initial.json').read_text());robot=m.Robot(ready['robot_description']['urdf_path']);robot.configure_contacts(2)
mesh=trimesh.load('/home/CNS2025331827/docs/grasp_small_obj/FingerEyeLab/assets/objects/manifest_native_obj/abc_'+case+'_native.obj',force='mesh')
last={}
for line in (ep/'steps.jsonl').open():
 row=json.loads(line);last[row['phase']]=row
result=dict(scope='PRIVATE offline geometry diagnostic; no input to policy',asset_bounds_m=mesh.bounds.tolist(),phases=[])
for phase,row in last.items():
 if phase not in ('s5_descend','s5_close','s5_close_observe','s5_proof','s5_lift','s5_hold'):continue
 pose=np.asarray(row['object_pose']);rotation=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix();q=np.asarray(row['actual_q'])
 points,normals,_,_=robot.tips(q);local=(points-pose[:3])@rotation
 closest,distance,faces=trimesh.proximity.closest_point(mesh,local)
 world=closest@rotation.T+pose[:3];object_normals=mesh.face_normals[faces]@rotation.T
 result['phases'].append(dict(phase=phase,step=row['step'],pad_points_world_m=points.tolist(),closest_surface_world_m=world.tolist(),gap_m=distance.tolist(),normal_alignment=(-np.sum(normals*object_normals,axis=1)).tolist(),object_world_z_bounds=((mesh.vertices@rotation.T+pose[:3])[:,2].min().item(),(mesh.vertices@rotation.T+pose[:3])[:,2].max().item()),tracking_error_max_rad=float(np.max(abs(np.asarray(row['target_q'])[6:]-q[6:])))))
(root/('private_single_'+case+'.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
