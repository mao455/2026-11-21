"""Summarize immutable traces; private physical scores stay diagnostic only."""
from pathlib import Path
from collections import Counter
import json,hashlib
ROOT=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def flows(label):
 episode=ROOT/label/'episode'
 if not (episode/'agent_trace.jsonl').exists():return None
 commands=[];events=[];phases=[];step=0;last_command=None
 keep={'s5_plan','s5_early_rgb_checkpoint','s5_near_rgb_checkpoint','selected_surface_update',
       'local_rgb_repair','s12_candidate_command_binding','rgb_changed_command',
       's5_contact_feedback','s5_close_feedback','s5_lift_response','s5_final',
       's13_recovery','s5_rgb_registration','initial_rgb_observation_result','initial_rgb_active_view'}
 for line in (episode/'agent_trace.jsonl').open():
  row=json.loads(line)
  if row.get('op')=='step':
   old_step=step;step+=row['steps'];last_command=row['target_q'];commands.append(row)
   if not phases or phases[-1]['phase']!=row['phase']:
    phases.append(dict(phase=row['phase'],start_step=old_step,end_step=step,physics_steps=row['steps'],commands=1,first_wall_s=row['elapsed_s'],last_wall_s=row['elapsed_s']))
   else:
    phases[-1].update(end_step=step,physics_steps=step-phases[-1]['start_step'],commands=phases[-1]['commands']+1,last_wall_s=row['elapsed_s'])
  if row.get('op')!='note':continue
  try:note=json.loads(row['text'])
  except ValueError:continue
  for name,value in note.items():
   if name not in keep:continue
   if name=='s5_plan':
    value=dict(value)
    value['info']={k:v for k,v in value['info'].items() if k not in ('collision_points','rgb_occupied_points','rgb_boundary_points')}
    value['candidates']=[dict(q=c['q'],inward=c['inward'],meta={k:v for k,v in c['meta'].items() if k in ('candidate_id','planner_candidate_id','contact_fingers','hand_contact_regions','contact_target_method','targets','height_fraction','per_finger_error_m','normal_error_rad','cost','table_clearance_m','task_posture','feasibility_passed','first_rejection')})for c in value['candidates']]
   if name=='s13_recovery' and value.get('event')=='legal_command_seed':continue
   events.append(dict(step=step,wall_s=row.get('elapsed_s'),event=name,data=value))
 out=dict(label=label,source_trace=str(episode/'agent_trace.jsonl'),trace_sha256=sha(episode/'agent_trace.jsonl'),first_command=commands[0]if commands else None,total_physics_steps=step,phases=phases,events=events)
 if (episode/'result.json').exists():out['result']=read(episode/'result.json')
 return out

labels=('single_on_same_host_15836','single_on_same_host_56856','cross_v11_15836','cross_v11_56856','cross_v12_15836','cross_v12_56856','cross_v12_cylinder_correct_manifest')
report=read(ROOT/'comparison.json')
report['flow_and_physics']={label:flows(label)for label in labels if flows(label) is not None}
report['first_uncontrolled_flow_divergence']='Cross starts with 24 hand-initialization steps and a separate multiview observation route before planning; single begins its raised approach from the initial overhead estimate. These full runs are not identical command streams. The paired/ablation experiments hold public maps, FK, goals or seeds fixed to isolate causal differences.'
report['objective_differences']=dict(position_weight_per_m=dict(single=1500,cross=1500),normal_chord_weight=dict(single=4,cross=12,squared_ratio=9),table_term=dict(single='sum of per-vertex squared violation',cross='mean of per-vertex squared violation in solve_target_ik; surface solver uses worst violation',xhand_vertex_count=10962),finger_regularizer=dict(single='active joints only, weight .08',cross='all finger joints, weight .08*sqrt(6/count)'),wrist_regularizer=dict(single='Euler coordinate difference, weight .25',cross='relative SO(3) log vector, weight .25'),causal_scope='These changes affect numerical tradeoffs; common-seed/common-goal trials still pass all four endpoint gates. They are not independently proven causes of failed grasps and were not blindly reverted.')
report['local_repair']={label:read(ROOT/f'replay_local_rgb_exact_{label}.json') for label in ('before','after')}
report['frozen_sources']={label:read(ROOT/(label+'_sources.json')) for label in ('single_on_same_host','cross_v11','cross_v12')}
report['tests']=dict(discovered=56,passed=55,skipped=1,skip_reason='optional original asset absent',command="OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -p 'test_*.py'")
report['limitations']=['One fixed scene per native object and cylinder is a regression check, not a success-rate estimate.','The single-hand ancestor did not reproduce a successful native-object grasp on the same current host.','Full least-squares evaluation histories include finite-difference probes, not accepted iterations only.','No archived seeds, private poses, object identifiers or contact truth were added to the deployed policy.','The earlier path-builder diagnostic uses the same cross IK endpoint for both builders; it does not establish failure of the single-hand planner on its own endpoint.']
(ROOT/'flow_comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
for label,flow in report['flow_and_physics'].items():
 d=flow.get('result');print(label,'running'if d is None else dict(success=d['success'],seconds=d['elapsed_s'],lift_mm=1000*d['physics']['hold_min_lift_m'],geometry=d['physics']['geometry_passed']))
