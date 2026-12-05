import sys,json
from pathlib import Path
import numpy as np
SRC=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(SRC));import strategy as s
ROOT=Path(__file__).resolve().parent.parent
out={}
for label in ['wuji_56856','threefinger_cylinder','wuji_cylinder']:
 ep=ROOT/'other_hands_v13'/label/'episode';ready=json.loads((ep/'public/initial.json').read_text());s._ACTIVE_DESCRIPTION=ready['robot_description'];robot=s.Robot()
 rows=[];binding=None;start=None;phase=0
 for line in (ep/'agent_trace.jsonl').open():
  r=json.loads(line)
  if r.get('op')!='note':continue
  d=json.loads(r['text'])
  if 's12_candidate_command_binding' in d:
   binding=d['s12_candidate_command_binding'];patches=binding['selected_patches'];robot.select_pair([p['finger']for p in patches]);robot.contact_points=np.array([p['point_m']for p in patches]);robot.contact_normals=np.array([p['outward_normal']for p in patches])
  if 's11_close_begin' in d: start=np.array(d['s11_close_begin']['points']);phase+=1
  if 's5_closure_action' in d:action=d['s5_closure_action']
  if 's11_probe_tracking' not in d:continue
  v=d['s11_probe_tracking'];qa=np.array(v['actual_q']);qc=np.array(v['target_q']);vel=np.array(v['actual_qvel']);pa=robot.tips(qa)[0];pc=robot.tips(qc)[0];dt=1e-5;vpad=(robot.tips(qa+dt*vel)[0]-robot.tips(qa-dt*vel)[0])/(2*dt)
  rows.append(dict(step=v['step'],phase=phase,squeeze_mm=(1000*np.array(action['squeeze_m'])).tolist(),pad_error_mm=(1000*np.linalg.norm(pc-pa,axis=1)).tolist(),pad_speed_mm_s=(1000*np.linalg.norm(vpad,axis=1)).tolist(),cmd_motion_mm=(1000*np.linalg.norm(pc-start,axis=1)).tolist(),reason=action['reason']))
 out[label]=rows
 print(label)
 for row in rows[0:6]+rows[-2:]:print(row)
(Path(__file__).parent/'closure_before.json').write_text(json.dumps(out,indent=2))
