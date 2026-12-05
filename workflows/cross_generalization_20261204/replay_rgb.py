from pathlib import Path
import sys,json,time,importlib.util
import numpy as np
from scipy.ndimage import binary_erosion
ROOT=Path(__file__).resolve().parent
FIX=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(FIX))
import strategy as fixed
spec=importlib.util.spec_from_file_location('original_strategy',ROOT/'compat_only/strategy.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
run=ROOT/'compat_xhand_56856/episode';ready=json.loads((run/'public/initial.json').read_text())
notes=[]
for line in (run/'agent_trace.jsonl').open():
 row=json.loads(line)
 if row['op']=='note':
  try:notes.append(json.loads(row['text']))
  except json.JSONDecodeError:pass
plan=next(n['s5_plan'] for n in notes if 's5_plan' in n)
info=dict(fixed._S3_ESTIMATE(ready['observation']), **{k:np.asarray(v) if isinstance(v,list) else v for k,v in plan['info'].items()})
cloud=info['collision_points'];points=cloud[:len(cloud)//8]+.0005
assert len(points)==13504
indices=np.rint((points-points.min(0))/.001).astype(int)
grid=np.zeros(indices.max(0)+1,dtype=bool);grid[tuple(indices.T)]=True
edge=grid&~binary_erosion(grid);boundary=points[edge[tuple(indices.T)]]
observations={}
for line in (run/'public_responses.jsonl').open():
 row=json.loads(line);obs=row.get('observation',{})
 if obs.get('step') in [2064,7530,8094]:observations[obs['step']]=obs
results=[]
for module,label in [(old,'original'),(fixed,'fixed')]:
 module._ACTIVE_DESCRIPTION=ready['robot_description'];module.CAMERAS=tuple(ready['robot_description']['fingereye_calibration'])
 robot=module.Robot()
 for step,obs in observations.items():
  volume=module._S3_VOLUME(robot,ready['robot_description']['fingereye_calibration'],info)
  volume.points=points.copy();volume.boundary=boundary.copy()
  before=time.process_time();refined,report=module.register_rgb_rigid(volume,obs,info)
  row=dict(version=label,step=step,cpu_s=time.process_time()-before,report=report,retained_points=len(volume.points))
  results.append(row);print(json.dumps(row),flush=True)
(ROOT/'rgb_replay_comparison.json').write_text(json.dumps(results,indent=2))
