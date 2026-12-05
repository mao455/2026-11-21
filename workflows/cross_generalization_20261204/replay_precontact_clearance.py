from pathlib import Path
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
for name in ['fixed_v4_xhand_cylinder','fixed_v5_xhand_56856']:
 run=root/name/'episode';ready=json.loads((run/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=ready['robot_description'];notes=[]
 for line in (run/'agent_trace.jsonl').open():
  a=json.loads(line)
  if a['op']=='note':
   try:notes.append(json.loads(a['text']))
   except json.JSONDecodeError:pass
 plan=next(n['s5_plan'] for n in notes if 's5_plan' in n)
 info={k:np.asarray(v) if isinstance(v,list) else v for k,v in plan['info'].items()}
 robot=s.Robot();checker=s.SelfAwareGeometry(robot,info)
 phases={};reference=None
 for line in (run/'steps.jsonl').open():
  a=json.loads(line)
  if a['step']==2304:reference=np.array(a['object_pose'])
  if a['phase'] in ['s5_early_rgb_settle','s5_near_rgb_settle']:phases.setdefault(a['phase'],a)
 for phase,a in phases.items():
  q=np.array(a['actual_q']);poses=robot.fk(q);distances=[]
  for link in checker.names:
   pose=poses[link];obj=checker.fcl.CollisionObject(checker.models[link],checker.fcl.Transform(pose[:3,:3],pose[:3,3]))
   d=checker.fcl.distance(obj,checker.object,checker.fcl.DistanceRequest(),checker.fcl.DistanceResult());distances.append((float(d),link))
  p=np.array(a['object_pose']);ang=None
  if reference is not None:ang=float((Rotation.from_quat(p[[4,5,6,3]])*Rotation.from_quat(reference[[4,5,6,3]]).inv()).magnitude())
  print(name,phase,a['step'],'min_clearance',min(distances),'lowest_hand',float(robot.vertices(poses)[:,2].min()),'hull_top',float(np.max(info['collision_points'][:,2])),'PRIVATE_motion_m',None if reference is None else float(np.linalg.norm(p[:3]-reference[:3])),'PRIVATE_rotation_rad',ang,flush=True)
