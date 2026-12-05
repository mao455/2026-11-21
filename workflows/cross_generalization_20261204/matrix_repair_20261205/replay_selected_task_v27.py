from pathlib import Path
import sys,json,itertools,numpy as np
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
EP=ROOT/'v23_threefinger_15836/episode';plans=[];previous=None
for line in (EP/'agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')!='note':continue
 d=json.loads(r['text'])
 if 's5_plan'in d:plans.append(d['s5_plan'])
 if 's6_target_change'in d:previous=d['s6_target_change']
old=plans[0]['candidates'][0];info={k:np.asarray(v)if isinstance(v,list)else v for k,v in plans[-1]['info'].items()}
cloud=info['collision_points'];assert len(cloud)%8==0
occupied=cloud[:len(cloud)//8]+.0005
reconstructed=np.concatenate([occupied+offset for offset in itertools.product([-.0005,.0005],repeat=3)])
np.testing.assert_allclose(cloud,reconstructed,rtol=0.,atol=1e-10)
info.update(rgb_occupied_points=occupied,rgb_voxel_m=.001)
q=np.zeros(len(old['q']));state=dict(robot=SimpleNamespace(select_pair=lambda *a:None),c=old,last=q,obs={'actual_q':q},ctx=None)
with patch.object(s,'apply_contact_geometry'),patch.object(s,'s5_note'):
 updated=s._s5_selected_surface_change(state,info,previous['extent_change_m'])
out=dict(scope='Public recorded RGB selected-goal revalidation only; no native geometry and no physical success claim',old_update=previous,new_update=updated,occupied_voxels=len(occupied))
(ROOT/'selected_task_replay_v27.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
