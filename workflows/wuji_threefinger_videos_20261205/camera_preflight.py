from pathlib import Path
import sys,json,importlib.util,numpy as np
root=Path(__file__).resolve().parent
old=root.parent/'cross_embodiment_recording_20261204/select_recording_camera.py'
spec=importlib.util.spec_from_file_location('camera_tools',old);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=root.parent/'cross_generalization_20261204/matrix_repair_20261205'
rows=[]
for label in ['v27_wuji_56856','v27_threefinger_56856']:
 ep=base/label/'episode'
 samples=[]
 with (ep/'steps.jsonl').open() as f:
  first=next(f);last=first
  for line in f:last=line
 samples=[json.loads(first),json.loads(last)]
 for stage,row in zip(['initial','final'],samples):
  hand,obj=m.world_meshes(ep,row)
  eye=np.array([.30,0,.37]);target=np.array([0,0,.07]);forward=target-eye;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
  def bounds(mesh):
   p=mesh.vertices-eye;z=p@forward
   pixels=np.c_[480+1145.31138153*(p@right)/z,360-1145.31138153*(p@up)/z]
   return {'pixels_min':pixels.min(0).tolist(),'pixels_max':pixels.max(0).tolist(),'world_min':mesh.bounds[0].tolist(),'world_max':mesh.bounds[1].tolist()}
  item={'label':label,'stage':stage,'hand':bounds(hand),'object':bounds(obj)}
  if stage=='final':item['object_visible_fraction']=m.visible_fraction(hand,obj,eye)
  rows.append(item);print(json.dumps(item),flush=True)
(root/'camera_preflight.json').write_text(json.dumps(rows,indent=2))
