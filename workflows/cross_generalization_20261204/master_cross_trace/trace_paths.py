from pathlib import Path
import sys,json,time,resource
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(SOURCE))
from trace_native_preservation import load_reference,serial
import strategy as s
resource.setrlimit(resource.RLIMIT_CPU,(180,185))
case=sys.argv[1];run=ROOT.parent/('fixed_v9_xhand_15836' if case=='15836' else 'fixed_v10_xhand_56856')/'episode'
ready=json.loads((run/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=ready['robot_description']
reference=load_reference(ROOT/'single_before_cross/strategy.py')
for line in (run/'agent_trace.jsonl').open():
 row=json.loads(line)
 if row.get('op')!='note':continue
 try:n=json.loads(row['text'])
 except ValueError:continue
 if 's5_plan' in n:plan=n['s5_plan'];break
for line in (run/'public_responses.jsonl').open():
 obs=json.loads(line).get('observation',{})
 if obs.get('step')==plan['step']:initial=np.array(obs['actual_q']);break
info={k:np.asarray(v) if isinstance(v,list) else v for k,v in plan['info'].items()}
record=json.loads((ROOT/f'ablation_{case}_v1/report.json').read_text())['trials'][0]
q=np.array(record['meta']['q']);inward=np.array(record['inward'])
initial=np.clip(initial,np.asarray(s.Robot().lo)+1e-7,np.asarray(s.Robot().hi)-1e-7)
result=[]
for label,module in [('single',reference),('cross',s)]:
 robot=module.Robot(ready['robot_description']['urdf_path']);robot.configure_contacts(2)
 checker=module.SelfAwareGeometry(robot,info)
 robot.ik_checker=checker
 if label=='cross':robot.ik_contact_info=None;robot.ik_surface_info=None
 audit=[]
 original=module._s12_path_gate
 def capture(*a,**kw):
  report=original(*a,**kw);audit.append(report)
  return report
 module._s12_path_gate=capture
 meta=dict(record['meta']);start=time.process_time()
 candidate=module._s12_complete_candidate(robot,checker,initial,q,inward,meta,True)
 row=dict(label=label,cpu_s=time.process_time()-start,accepted=candidate is not None,meta=meta,path_audits=audit)
 if candidate:
  row['commands']=[dict(q=np.asarray(v).tolist(),steps=n,phase=phase) for v,n,phase in candidate['prefix']]
 result.append(row)
 (ROOT/f'paths_legal_start_{case}.json').write_text(json.dumps(serial(result),indent=2))
 print(json.dumps(dict(label=label,cpu_s=row['cpu_s'],accepted=row['accepted'],reason=meta.get('first_rejection'),first_path_rejection=meta.get('path_audit',{}).get('first_rejection'))),flush=True)
