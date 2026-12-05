from pathlib import Path
import sys,json,signal,cProfile,pstats
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'compat_only'))
import strategy as s
run=ROOT/'compat_xhand_56856/episode'
ready=json.loads((run/'public/initial.json').read_text())
s._ACTIVE_DESCRIPTION=ready['robot_description']
notes=[]
for line in (run/'agent_trace.jsonl').read_text().splitlines():
    row=json.loads(line)
    if row['op']=='note':
        try:notes.append(json.loads(row['text']))
        except json.JSONDecodeError:pass
plan=next(n['s5_plan'] for n in reversed(notes) if 's5_plan' in n)
binding=next(n['s12_candidate_command_binding'] for n in reversed(notes) if 's12_candidate_command_binding' in n)
c=next(c for c in plan['candidates'] if c['meta']['candidate_id']==binding['candidate_id'])
arrived=next(n['s5_arrived'] for n in reversed(notes) if 's5_arrived' in n)
robot=s.Robot();meta=c['meta']
robot.select_pair(meta['contact_fingers'],meta['hand_contact_regions']);s.apply_contact_geometry(robot,meta)
info={k:np.asarray(v) if isinstance(v,list) else v for k,v in plan['info'].items()}
checker=s.SelfAwareGeometry(robot,info);robot.ik_checker=checker
prof=cProfile.Profile()
def stop(signum,frame):raise TimeoutError('20 CPU seconds profiling sample')
signal.signal(signal.SIGPROF,stop)
try:
    signal.setitimer(signal.ITIMER_PROF,20)
    prof.enable()
    nodes,amount,audit=s._s5_initial_close_motion(robot,checker,np.array(arrived['actual_q']),np.array(c['q']),np.array(c['points']),np.array(c['inward']))
    print('audit',audit)
except TimeoutError as exc:print(exc)
finally:
    prof.disable();signal.setitimer(signal.ITIMER_PROF,0)
    prof.dump_stats(str(ROOT/'closure_profile.prof'))
    pstats.Stats(prof).strip_dirs().sort_stats('cumtime').print_stats(18)
