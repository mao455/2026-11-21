from pathlib import Path
import sys,json,numpy as np,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
from trace_probe_coverage import public_voxel_info
from contact_intent import ObservedContactSupport
from closure_task import probe_coverage
EP=ROOT/'v27_threefinger_cylinder/episode';s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 d=json.loads(line)
 if d.get('op')!='note':continue
 note=json.loads(d['text'])
 if 's5_plan'in note:plan=note['s5_plan'];break
info,encoding=public_voxel_info(plan['info']);checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker;results=[]
for c in plan['candidates']:
 m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m);q=np.asarray(c['q']);points=robot.tips(q)[0];start=time.process_time()
 nodes,preview=s._s5_servo_preview(robot,checker,q,q,points,np.array(c['inward']))
 available=preview.get('achievable_squeeze_per_contact_m',preview.get('achievable_squeeze_m'))
 coverage=None if available is None else probe_coverage(available,ObservedContactSupport(info).ray_entries(points,c['inward']),[r['position_uncertainty_m']for r in m['contact_regions']])
 row=dict(candidate=m['candidate_id'],cpu_s=time.process_time()-start,old_preview=m['lift_tail_audits']['servo'],new_preview=preview,coverage=coverage,nodes=len(nodes));results.append(row)
 (ROOT/'candidate_previews_v31.json').write_text(json.dumps(dict(scope='same public candidate/voxel cloud; current checked nominal closure preview, no physical feedback or success claim',candidates=results),indent=2))
 print(row['candidate'],'cpu',row['cpu_s'],'travel',available,'coverage',coverage['minimum_fraction']if coverage else None,flush=True)
