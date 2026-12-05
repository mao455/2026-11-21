from pathlib import Path
import sys,json,numpy as np,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
EP=ROOT/'v32_threefinger_cylinder/episode';initial=json.loads((EP/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=initial['robot_description'];robot=s.Robot()
observations={}
for line in (EP/'public_responses.jsonl').open():
 d=json.loads(line).get('observation',{})
 if 'actual_q' not in d:continue
 if d['step']>6432:break
 for frame in [d['initial_overhead'],*d['fingereye'].values()]:frame['rgb_path']=str(EP/'public'/Path(frame['rgb_path']).name)
 observations[d['step']]=d
step=0;first=None;last=None;plan=None;update=None;stationary=[];actual=None
for line in (EP/'agent_trace.jsonl').open():
 d=json.loads(line)
 if d.get('op')=='step':
  if d['phase']=='observe_parallax' and first is None:first=step
  step+=d['steps'];last=np.array(d['target_q'])
  if step>6432:break
 if d.get('op')!='note':continue
 n=json.loads(d['text'])
 if 's5_plan'in n:plan=n['s5_plan']
 if 'selected_surface_update'in n:update=n['selected_surface_update']
 if 's5_stationary_rgb'in n:stationary.append(n['s5_stationary_rgb']['step'])
 if 'local_rgb_repair'in n:failure=n['local_rgb_repair'];break
assert plan and update
info=s._S3_ESTIMATE(observations[0]);volume=s._S3_VOLUME(robot,s._ACTIVE_DESCRIPTION['fingereye_calibration'],info)
for st in sorted(set([first,*stationary])):
 report=volume.carve(observations[st],fuse=True)
 print('public carve',st,report.get('fused_frames'),report.get('occupied_voxels'),flush=True)
state=dict(info=info,volume=volume,obs=observations[6408]);info,_=s.s5_rgb_envelope(state,report)
assert len(info['rgb_occupied_points'])==25422,len(info['rgb_occupied_points'])
c=plan['candidates'][0];m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
actual=np.asarray(observations[6432]['actual_q']);checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker;opposition=m.get('contact_target_method')=='precontact_opposition';robot.ik_contact_info=None if opposition else info;robot.ik_surface_info=None;robot.ik_seed_hints=[np.asarray(c['q'])];robot.surface_search_start_cpu=time.process_time();robot.candidate_cpu_budget_s=12.
targets=np.array(update['updated_targets_m']);inward=-np.array(update['updated_normals']);q,meta=s.solve_target_ik(robot,actual,targets,inward);robot.ik_seed_hints=None
selected=next((r for r in m.get('approach_search',[])if r.get('selected')),{})
rise=float(m.get('local_palm_rise_m',selected.get('palm_rise_m',0.)));opening=float(m.get('local_opening_m',selected.get('opening_m',.006)));legal=np.clip(actual,robot.lo,robot.hi)
alt=s.shorter_equivalent_wrist(robot,q,legal);rows=[]
for label,endpoint in [('original',q),('equivalent',alt)]:
 if endpoint is None:continue
 points=robot.tips(endpoint)[0];prefix=s._s5_local_approach_prefix(robot,legal,endpoint,points,inward,opening,rise)
 audit=s._s12_path_gate(robot,checker,legal,prefix)
 row=dict(label=label,q=endpoint.tolist(),steps=sum(n for _,n,_ in prefix),path=audit,palm_difference=float(np.max(abs(robot.tips(endpoint)[3][robot.palm_link]-robot.tips(q)[3][robot.palm_link]))),pad_difference_m=float(np.max(abs(points-robot.tips(q)[0]))))
 rows.append(row);print(label,'steps',row['steps'],'path',audit['passed'],'first',audit.get('first_rejection'),flush=True)
(ROOT/'local_branch_replay_v32.json').write_text(json.dumps(dict(scope='exact public RGB fusion reconstruction with25422voxels, original near target solve and local path; no physics command',first_carve_step=first,failure=failure,rows=rows),indent=2))

class Context:
 def __init__(self):self.notes=[]
 def note(self,text):self.notes.append(json.loads(text))
context=Context();candidate=dict(c,q=np.asarray(c['q']),points=np.asarray(c['points']),inward=np.asarray(c['inward']))
state=dict(robot=robot,hand=robot.description,info=info,checker=checker,volume=volume,obs=observations[6432],ctx=context,last=last,c=candidate,actual_grasps=0,attempt=1)
passed=s._s5_local_rgb_repair(state,update)
result=dict(passed=passed,notes=context.notes,scope='public RGB reconstructed; full current local repair including close/lift preview; no command sent')
if passed:result.update(candidate_id=state['c']['meta']['candidate_id'],path=state['c']['meta']['path_audit'],preview=state['c']['meta']['lift_tail_audits'],q=state['c']['q'].tolist())
(ROOT/'local_branch_actual_v33.json').write_text(json.dumps(result,indent=2))
print('actual shared local repair',passed,flush=True)
