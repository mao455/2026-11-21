from pathlib import Path
import json,sys
import numpy as np
B=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj');sys.path.insert(0,str(B))
from hand_description import HandDescription
from anatomical_grasp import describe
M=Path(__file__).resolve().parent;report=[]
for p in sorted(M.glob('v35init*/episode/result.json')):
 result=json.loads(p.read_text())['physics']
 if not result['success']:continue
 d=json.loads((p.parent.parent/'hand_model/description.json').read_text());hand=HandDescription(d['urdf_path'],joint_names=d['joint_names'],base_joint_names=d['base_joint_names']);frame=describe(hand,d['palm_link'],d['pads'])
 for x in map(json.loads,(p.parent/'agent_trace.jsonl').read_text().splitlines()):
  if x['op']!='note':continue
  bind=json.loads(x['text']).get('s12_candidate_command_binding')
  if bind is not None:break
 rot=hand.fk(bind['planned_q'])[d['palm_link']][:3,:3];old=rot@d['task_frame']['forward_axis_in_palm'];new=rot@frame['forward_axis_in_palm']
 row=dict(case=p.parent.parent.name,physical_success=True,old_forward_tilt_deg=float(np.degrees(np.arccos(np.clip(-old[2],-1,1)))),new_approach_kind=frame['approach_kind'],new_axis_tilt_deg=float(np.degrees(np.arccos(np.clip(-new[2],-1,1)))),new_tilt_limit_deg=float(np.degrees(frame['maximum_tilt_rad'])),new_axis_rejects_previous_success=bool(np.arccos(np.clip(-new[2],-1,1))>frame['maximum_tilt_rad']))
 report.append(row);print(json.dumps(row),flush=True)
(M/'orientation_alternatives_v39.json').write_text(json.dumps(dict(scope='offline replay of recorded successful poses; changing task axis and tightening its cone is not capability-preserving',cases=report),indent=2))
