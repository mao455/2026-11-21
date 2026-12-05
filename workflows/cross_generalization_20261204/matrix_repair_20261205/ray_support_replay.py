from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
from contact_intent import ObservedContactSupport
info=dict(rgb_occupied_points=np.load(ROOT/'carving_replay_v18.npz')['points_1.0']);model=ObservedContactSupport(info)
plan=None
for line in (ROOT/'v18_wuji_15836/episode/agent_trace.jsonl').open():
 r=json.loads(line)
 if r.get('op')=='note':
  d=json.loads(r['text'])
  if 's5_plan'in d:plan=d['s5_plan'];break
out=[]
for c in plan['candidates']:
 m=c['meta'];cap=m['lift_tail_audits']['servo']['achievable_squeeze_m'];points=np.array(c['points']);inward=np.array(c['inward']);rows=[]
 for p,n in zip(points,inward):
  rays=[]
  for jitter in np.r_[np.zeros((1,3)),np.eye(3)*.0015,-np.eye(3)*.0015]:
   samples=p+jitter+np.arange(0,cap+.00025,.00025)[:,None]*n
   gaps=np.linalg.norm(model.offsets(samples),axis=1);rays.append(dict(jitter_mm=(jitter*1000).tolist(),min_gap_mm=float(gaps.min()*1000),backed=bool(np.any(gaps<.0008))))
  rows.append(rays)
 out.append(dict(candidate=m.get('candidate_id'),available_mm=cap*1000,rays=rows,coverage=[sum(x['backed']for x in row)/len(row)for row in rows]))
(ROOT/'ray_support_replay_v18.json').write_text(json.dumps(out,indent=2));print(json.dumps([{k:v for k,v in row.items()if k!='rays'}for row in out],indent=2))
