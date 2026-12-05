from pathlib import Path
import sys,json,time
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
run=root/'compat_xhand_15836/episode';ready=json.loads((run/'public/initial.json').read_text())
s._ACTIVE_DESCRIPTION=ready['robot_description'];s.CAMERAS=tuple(ready['robot_description']['fingereye_calibration'])
info=s._S3_ESTIMATE(ready['observation']);robot=s.Robot();volume=s._S3_VOLUME(robot,ready['robot_description']['fingereye_calibration'],info)
observations={}
for line in (run/'public_responses.jsonl').open():
 row=json.loads(line);obs=row.get('observation',{})
 if obs.get('step') in [2424,9246,9486]:observations[obs['step']]=obs
for step,obs in observations.items():
 report=volume.carve(obs,fuse=True)
 print(step,'hand_min_z',robot.vertices(robot.fk(np.array(obs['actual_q'])))[:,2].min(),json.dumps(report),flush=True)
