from pathlib import Path
from types import SimpleNamespace
import sys,json,time,resource
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
resource.setrlimit(resource.RLIMIT_CPU,(100,105))
run=ROOT/'fixed_v7_xhand_15836/episode';ready=json.loads((run/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=ready['robot_description']
for line in (run/'agent_trace.jsonl').open():
 row=json.loads(line)
 if row['op']!='note':continue
 try:n=json.loads(row['text'])
 except ValueError:continue
 if 's5_plan' in n:plan=n['s5_plan']
for line in (run/'public_responses.jsonl').open():
 obs=json.loads(line).get('observation',{})
 if obs.get('step')==plan['step']:observation=obs
info={k:np.asarray(v) if isinstance(v,list) else v for k,v in plan['info'].items()}
robot=s.Robot();checker=s.SelfAwareGeometry(robot,info);prior=np.array(observation['actual_q']);initial=np.clip(prior,robot.lo+1e-7,robot.hi-1e-7)
notes=[]
def note(text):
 n=json.loads(text);notes.append(n)
 for key in ['cross_region_search','cross_region_reachability']:
  if key in n:
   row=n[key];print(key,json.dumps({k:row.get(k) for k in ['fingers','pair','cpu_s','budget_cpu_s','accepted','rejections','partial_ranked_count','status']}),flush=True)
ctx=SimpleNamespace(robot_description=ready['robot_description'],note=note)
state=dict(ctx=ctx,attempt=1,actual_grasps=0,obs=observation)
started=time.process_time()
choices,rejected=s.expanded_contact_candidates(state,robot,info,prior,checker,initial,[np.array(plan['axis_world'])],(.85,.6,.4),0.,'public_replay',preferred_static=True,planning_deadline_cpu=started+55.)
report=dict(cpu_s=time.process_time()-started,accepted=len(choices),rejected=len(rejected),notes=notes,scope='public RGB and encoder replay; no simulation or private inputs')
(ROOT/'replay_region_budget.json').write_text(json.dumps(report,indent=2))
print('completed',report['cpu_s'],'accepted',len(choices),'rejected',len(rejected),flush=True)
