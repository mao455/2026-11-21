import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,importlib.util
import numpy as np,trimesh
from scipy.spatial.transform import Rotation
ROOT=Path('/home/CNS2025331827/docs/grasp_small_obj/FingerEyeLab/outputs/wuji_threefinger_videos_20261205/parallel_three')
sys.path.insert(0,str(ROOT/'source_fast_audit'))
import nonconvex_object_audit as ref
from geometry_acceleration import install_concave_extrema
old_outer=ref.ConcaveAudit.check;old_inner=ref.AuthoredMeshAudit.check
install_concave_extrema();fast_outer=ref.ConcaveAudit.check;fast_inner=ref.AuthoredMeshAudit.check
from hand_description import HandDescription
model=HandDescription(ROOT/'runs/threefinger_abc_15836/hand_model/hand.urdf')
base_spec=next(r for r in model.collision_meshes if r['link']=='base_link')
large=trimesh.load(base_spec['path'],force='mesh');large.apply_scale(base_spec['scale']);large.apply_transform(np.asarray(base_spec['origin']))
small=trimesh.creation.icosphere(subdivisions=2,radius=.003)
report={'cases':[],'large_mesh_vertices':len(large.vertices),'mismatches':0}
rng=np.random.default_rng(271)
for obj in ['abc_15836','abc_56856']:
 scene=json.loads((ROOT/f'runs/threefinger_{obj}/episode/scene.json').read_text());object_mesh=trimesh.load(scene['mesh'],force='mesh')
 audit=ref.ConcaveAudit({'large_cad':large,'probe':small},object_mesh)
 for index in range(16):
  q=Rotation.random(random_state=rng).as_quat()[[3,0,1,2]]
  position=np.array([.0,.0,.40]) if index<8 else np.array([.16,-.13,.20])
  probe=(rng.uniform(-.025,.025,3) if index<12 else np.array([0.,0.,.06]))
  body={'large_cad':np.r_[position,q],'probe':np.r_[probe,[1.,0.,0.,0.]]};op=np.array([0.,0.,0.,1.,0.,0.,0.])
  ref.AuthoredMeshAudit.check=old_inner
  start=time.perf_counter();expected=old_outer(audit,body,op);original_s=time.perf_counter()-start
  ref.AuthoredMeshAudit.check=fast_inner
  start=time.perf_counter();actual=fast_outer(audit,body,op);optimized_s=time.perf_counter()-start
  diff={k:[expected[k],actual[k]] for k in expected if (abs(expected[k]-actual[k])>1e-12 if k in ['hand_table_min_z','object_min_z'] else expected[k]!=actual[k])}
  if diff:report['mismatches']+=1
  row=dict(object=obj,index=index,original_s=original_s,optimized_s=optimized_s,differences=diff);report['cases'].append(row);print(json.dumps(row),flush=True)
report['original_s']=sum(r['original_s'] for r in report['cases']);report['optimized_warm_s']=sum(r['optimized_s'] for r in report['cases'] if r['index']>0);report['original_warm_s']=sum(r['original_s'] for r in report['cases'] if r['index']>0)
(ROOT/'acceleration_equivalence.json').write_text(json.dumps(report,indent=2));print('REPORT',json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)
assert report['mismatches']==0
