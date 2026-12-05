import pathlib,json,hashlib,numpy as np,trimesh,sys
ROOT=pathlib.Path(__file__).resolve().parent
LAB=ROOT/'source/FingerEyeLab';E=LAB/'experiments/rax_dexbin_tinyobj'
ASSETS=LAB/'assets/objects/video_selection_convex_20261204';ASSETS.mkdir(parents=True,exist_ok=True)
CASES=ROOT/'convex_cases';CASES.mkdir(exist_ok=True)
source=pathlib.Path('/home/CNS2025331827/docs/grasp_small_obj/FingerEyeLab/assets/objects/manifest_native_obj')
selected=[('78128','rounded_barrel'),('199784','beveled_wheel'),('699849','pointed_cone'),('781904','pyramid'),('328629','asymmetric_wedge'),('83992','slanted_prism'),('805600','hexagonal_prism'),('181508','thin_rounded_pin')]
sys.path[:0]=[str(E),str(E.parent/'rax_tinyobj_round1')]
from round8_convex_audit import Audit
objects=[];jobs=[]
for index,(identity,label) in enumerate(selected):
 original=source/f'abc_{identity}_native.obj';mesh=trimesh.load(original,force='mesh',process=True)
 scale=.028/max(mesh.extents);mesh.apply_scale(scale)
 if identity=='199784':mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
 translation=np.r_[-mesh.bounds.mean(axis=0)[:2],-mesh.bounds[0,2]];mesh.apply_translation(translation)
 assert mesh.is_watertight and mesh.volume>0
 audit=Audit({},mesh)
 output=ASSETS/f'abc_{identity}_{label}.obj';mesh.export(output)
 record=dict(object_id=f'abc_{identity}',asset=str(output.relative_to(LAB)),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),source_asset=str(original),source_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),uniform_scale=scale,translation_m=translation.tolist(),extents_m=mesh.extents.tolist(),label=label,original_geometry_audit_preflight='passed')
 objects.append(record)
 for hand in ['wuji','threefinger']:
  case=dict(object_id=record['object_id'],dx=.004,dy=-.003,yaw=.15 if hand=='wuji' else .39269908169872414,mass_kg=.007,friction=.82,noise_seed=241300+index,rgb_noise_std=0)
  path=CASES/f'{hand}_{identity}.json';path.write_text(json.dumps(case,indent=2)+'\n')
  jobs.append(dict(hand=hand,object_id=record['object_id'],label=label,case_file=str(path),session=str(ROOT/'runs'/f'{hand}_{identity}_01')))
(ROOT/'convex_objects.json').write_text(json.dumps(dict(objects=objects),indent=2)+'\n')
(ROOT/'convex_jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
code=(ROOT/'run_recording_queue.py').read_text().replace("ROOT/'objects.json'","ROOT/'convex_objects.json'").replace("ROOT/'planned_jobs.json'","ROOT/'convex_jobs.json'").replace("f'queue_{a.skip_objects}_{a.max_objects}.json'","f'convex_queue_{a.skip_objects}_{a.max_objects}.json'")
(ROOT/'run_convex_queue.py').write_text(code)
print('prepared',len(objects),'native non-box convex objects; all pass unchanged geometry preflight')
