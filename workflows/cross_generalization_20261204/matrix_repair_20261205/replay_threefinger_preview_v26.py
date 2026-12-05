from pathlib import Path
import sys,json,numpy as np,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
EP=ROOT/'v23_threefinger_15836/episode'
s._ACTIVE_DESCRIPTION=json.loads((EP/'public/initial.json').read_text())['robot_description'];robot=s.Robot()
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 's5_plan'in d:plan=d['s5_plan'];break
rows=[]
for c in plan['candidates'][:1]:
 m=c['meta'];robot.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(robot,m)
 info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plan['info'].items()}
 checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
 robot.surface_search_start_cpu=time.process_time();robot.candidate_cpu_budget_s=60.
 q=np.array(c['q']);points=np.array(c['points']);inward=np.array(c['inward'])
 path,audit=s._s5_servo_preview(robot,checker,q,q,points,inward,cap=s.S5_FIRST_CAP)
 row=dict(candidate=m['candidate_id'],audit=audit,nodes=len(path));rows.append(row)
 print(json.dumps(row),flush=True)
(ROOT/'threefinger_preview_replay_v26.json').write_text(json.dumps(dict(scope='public URDF/q nominal closure and lift preview, no executed physics or contact claim',rows=rows),indent=2))
