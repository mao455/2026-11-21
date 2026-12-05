import pathlib,json,hashlib,numpy as np,trimesh
ROOT=pathlib.Path(__file__).resolve().parent
LAB=ROOT/'source/FingerEyeLab'
ASSETS=LAB/'assets/objects/video_selection_20261204';ASSETS.mkdir(parents=True,exist_ok=True)
CASES=ROOT/'cases';CASES.mkdir(exist_ok=True)
source=pathlib.Path('/home/CNS2025331827/docs/grasp_small_obj/FingerEyeLab/assets/objects/manifest_native_obj')
selected=[('917706','slotted_sleeve'),('712698','lobed_hub'),('384833','flanged_sleeve'),('899222','hex_collar'),('300857','splined_sleeve'),('960932','drilled_flange'),('161250','splined_nut'),('300071','double_bore_housing'),('480016','toothed_pulley'),('302686','spool'),('654832','thin_flange'),('237551','threaded_ring'),('252028','flanged_cap'),('151730','bearing_ring'),('253893','gear_bracket')]
objects=[];jobs=[]
for index,(identity,label) in enumerate(selected):
 original=source/f'abc_{identity}_native.obj';mesh=trimesh.load(original,force='mesh',process=True)
 scale=min(1.,.030/max(mesh.extents));mesh.apply_scale(scale)
 translation=np.r_[-mesh.bounds.mean(axis=0)[:2],-mesh.bounds[0,2]];mesh.apply_translation(translation)
 assert mesh.is_watertight and mesh.volume>0
 output=ASSETS/f'abc_{identity}_{label}.obj';mesh.export(output)
 record=dict(object_id=f'abc_{identity}',asset=str(output.relative_to(LAB)),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),source_asset=str(original),source_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),uniform_scale=scale,translation_m=translation.tolist(),extents_m=mesh.extents.tolist(),label=label)
 objects.append(record)
 for hand in ['wuji','threefinger']:
  case=dict(object_id=record['object_id'],dx=.004,dy=-.003,yaw=.15 if hand=='wuji' else .39269908169872414,mass_kg=.007,friction=.82,noise_seed=241200+index,rgb_noise_std=0)
  path=CASES/f'{hand}_{identity}.json';path.write_text(json.dumps(case,indent=2)+'\n')
  jobs.append(dict(hand=hand,object_id=record['object_id'],label=label,case_file=str(path),session=str(ROOT/'runs'/f'{hand}_{identity}_01')))
(ROOT/'objects.json').write_text(json.dumps(dict(objects=objects),indent=2)+'\n')
(ROOT/'planned_jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
print('prepared',len(objects),'non-box ABC objects,',len(jobs),'cases')
