import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh
B=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj');sys.path.insert(0,str(B))
from hand_description import HandDescription
M=Path(__file__).resolve().parent
fig=plt.figure(figsize=(17,11));report=[]
for i,name in enumerate(('v35init_xhand_15836','v35init_wuji_cylinder','v35init_threefinger_15836')):
 d=json.loads((M/name/'hand_model/description.json').read_text());h=HandDescription(d['urdf_path'],joint_names=d['joint_names'],base_joint_names=d['base_joint_names']);notes={}
 for x in map(json.loads,(M/name/'episode/agent_trace.jsonl').read_text().splitlines()):
  if x['op']=='note':
   for k,v in json.loads(x['text']).items():notes.setdefault(k,[]).append(v)
 bind=notes['s12_candidate_command_binding'][0];planned=np.array(bind['planned_q']);patches=bind['selected_patches'];meshes=[]
 for entry in h.collision_meshes:
  mesh=trimesh.load(entry['path'],force='mesh',process=True);mesh.apply_scale(entry['scale']);mesh.apply_transform(entry['origin']);meshes.append((entry['link'],mesh))
 for j,q in enumerate((np.array(d['initial_q']),planned)):
  fk=h.fk(q);ax=fig.add_subplot(2,3,j*3+i+1,projection='3d');allv=[]
  for link,mesh in meshes:
   v=mesh.vertices@fk[link][:3,:3].T+fk[link][:3,3];allv.append(v);faces=mesh.faces
   if len(faces)>1600:faces=faces[::int(np.ceil(len(faces)/1600))]
   ax.add_collection3d(Poly3DCollection(v[faces],alpha=.15,facecolor='steelblue',edgecolor='none'))
  centers=[];p=[];n=[]
  for patch in patches:
   T=fk[patch['link']];point=T[:3,:3]@patch['point_m']+T[:3,3];normal=T[:3,:3]@patch['outward_normal'];p.append(point);n.append(normal)
   ax.scatter(*point,color='red',s=25);ax.quiver(*point,*normal,length=.025,color='red')
   row=next(r for r in d['pads']if r['finger']==patch['finger']);centers.append(T[:3,:3]@row.get('assembly_centroid_local_m', next(mesh.centroid for link,mesh in meshes if link==patch['link']))+T[:3,3])
  p=np.array(p);n=np.array(n);centers=np.array(centers);axis=fk[d['palm_link']][:3,:3]@d['task_frame']['forward_axis_in_palm'];palm=fk[d['palm_link']][:3,3];ax.quiver(*palm,*axis,length=.08,color='green')
  if j:
   object_points=np.array(notes['s5_plan'][0]['info'].get('collision_points',[]));print(name,'info keys',list(notes['s5_plan'][0]['info']))
   if object_points.ndim==2:
    ax.scatter(*object_points[::max(1,len(object_points)//300)].T,color='orange',s=3)
   direction=(p[1]-p[0]);direction/=np.linalg.norm(direction);obj=p.mean(0)
   record=dict(case=name,selected=[r['finger']for r in patches],task_tilt_deg=float(np.degrees(np.arccos(np.clip(-axis[2],-1,1)))),
    normal_to_other_finger_cos=[float(n[0]@direction),float(n[1]@-direction)],
    body_centers_separation_along_contact_axis_m=float((centers[1]-centers[0])@direction),
    contact_separation_m=float(np.linalg.norm(p[1]-p[0])),body_centers=centers.tolist(),contact_points=p.tolist(),selected_patches=patches,
    joint_fractions=((q[6:]-h.lower[6:])/(h.upper[6:]-h.lower[6:])).tolist());report.append(record)
  vertices=np.concatenate(allv);mid=(vertices.max(0)+vertices.min(0))/2;radius=np.ptp(vertices,axis=0).max()*.55
  ax.set_xlim(mid[0]-radius,mid[0]+radius);ax.set_ylim(mid[1]-radius,mid[1]+radius);ax.set_zlim(mid[2]-radius,mid[2]+radius);ax.set_box_aspect([1,1,1]);ax.view_init(22,40);ax.set_title(name.split('_')[1]+(' reset' if j==0 else ' planned grasp'));ax.set_xlabel('X');ax.set_ylabel('Y');ax.set_zlabel('Z')
fig.tight_layout();fig.savefig(M/'posture_v35_audit.png',dpi=140);(M/'posture_v35_audit.json').write_text(json.dumps(report,indent=2))
for r in report:print({k:v for k,v in r.items()if k not in ('selected_patches','body_centers','contact_points')})
