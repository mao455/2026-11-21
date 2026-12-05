from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from contact_intent import ObservedContactSupport
from closure_task import probe_coverage
from contact_regions import sort_task_candidates

def restore_public_voxels(info):
 info={k:np.asarray(v)if isinstance(v,list)else v for k,v in info.items()}
 cloud=info['collision_points'];assert len(cloud)%8==0
 blocks=cloud.reshape(8,-1,3);centers=blocks.mean(0)
 edges=np.array([(blocks[i]-blocks[0]).mean(0)for i in [4,2,1]])
 sizes=np.linalg.norm(edges,axis=1);assert np.max(abs(sizes-.001))<1e-10
 axes=(edges/sizes[:,None]).T
 assert np.max(abs(axes.T@axes-np.eye(3)))<1e-10 and np.linalg.det(axes)>0.
 offsets=np.array([[a,b,c]for a in [-.0005,.0005]for b in [-.0005,.0005]for c in [-.0005,.0005]])@axes.T
 residual=float(np.max(abs(blocks-centers[None,:,:]-offsets[:,None,:])))
 assert residual<1e-10,('Not an exact eight-corner voxel encoding',residual)
 pose=np.eye(4);pose[:3,:3]=axes
 info.update(rgb_occupied_points=centers,rgb_voxel_m=.001,rgb_pose_matrix=pose)
 return info,dict(voxels=len(centers),maximum_corner_reconstruction_error_m=residual,rotation=axes.tolist(),source='validated ordered eight-corner blocks in recorded public collision_points')
out={}
for hand in ['xhand','wuji','threefinger']:
 for obj in ['cylinder','15836']:
  label=f'v27_{hand}_{obj}';ep=ROOT/label/'episode'
  s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
  plan=None
  for line in (ep/'agent_trace.jsonl').open():
   d=json.loads(line)
   if d.get('op')!='note':continue
   n=json.loads(d['text'])
   if 's5_plan'in n:plan=n['s5_plan'];break
  assert plan is not None,label
  info,encoding=restore_public_voxels(plan['info'])
  support=ObservedContactSupport(info);candidates=plan['candidates'];old=[c['meta']['candidate_id']for c in candidates];rows=[]
  for c in candidates:
   m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
   actual=robot.tips(np.asarray(c['q']))[0]
   preview=m['lift_tail_audits']['servo'];entry=support.ray_entries(actual,c['inward'])
   available=preview.get('achievable_squeeze_per_contact_m',preview['achievable_squeeze_m'])
   coverage=probe_coverage(available,entry,[r['position_uncertainty_m']for r in m['contact_regions']]);m['closure_coverage']=coverage
   rows.append(dict(candidate_id=m['candidate_id'],coverage=coverage,actual_fk_points_m=actual.tolist(),cached_points_difference_m=np.linalg.norm(actual-c['points'],axis=1).tolist()))
  new=[c['meta']['candidate_id']for c in sort_task_candidates(candidates)]
  out[label]=dict(original_order=old,new_order=new,voxel_encoding=encoding,candidates=rows)
  print(label,'order',old,'->',new,'fractions',[round(r['coverage']['minimum_fraction'],4)for r in rows],flush=True)
(ROOT/'coverage_replay_v30.json').write_text(json.dumps(dict(scope='fixed recorded public candidate FK geometry, exactly reconstructed public voxel cloud, conservative checked FK travel and declared uncertainty; ranking only, not physics; v27 previews use minimum travel across contacts',cases=out),indent=2))
