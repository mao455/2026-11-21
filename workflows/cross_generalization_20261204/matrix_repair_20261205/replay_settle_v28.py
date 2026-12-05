from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
import strategy as s
out={}
for label,ranges in [('wuji_15836',[(7100,7170),(7190,7254),(7270,7338),(7350,7422)]),('wuji_cylinder',[(15930,15996),(16010,16080)])]:
 ep=ROOT/('v27_'+label)/'episode';s._ACTIVE_DESCRIPTION=json.loads((ep/'public/initial.json').read_text())['robot_description'];r=s.Robot()
 for line in (ep/'agent_trace.jsonl').open():
  d=json.loads(line)
  if d.get('op')=='note':
   n=json.loads(d['text'])
   if 's5_plan' in n:plan=n['s5_plan']
   if 's11_close_begin' in n:break
 c=plan['candidates'][0];m=c['meta'];r.select_pair(m['contact_fingers'],m['hand_contact_regions']);s.apply_contact_geometry(r,m)
 rows=[]
 for line in (ep/'public_responses.jsonl').open():
  d=json.loads(line);o=d.get('observation',{});step=o.get('step',-1)
  if any(a<=step<=b for a,b in ranges):
   p,n,_,poses=r.tips(o['actual_q']);T=poses[r.palm_link];p=(p-T[:3,3])@T[:3,:3];rows.append((step,p))
 report=[]
 for a,b in ranges:
  samples=[(st,p)for st,p in rows if a<=st<=b];st=np.array([x[0]for x in samples]);p=np.array([x[1]for x in samples]);tail=p[st>=b-24]
  report.append(dict(steps=[a,b],samples=len(samples),tail_span_m=np.linalg.norm(np.ptp(tail,axis=0),axis=1).tolist(),tail_mean_m=tail.mean(axis=0).tolist(),average_speed_m_s=(np.linalg.norm(p[-1]-p[0],axis=1)/((st[-1]-st[0])/120)).tolist()))
 out[label]=report
print(json.dumps(out,indent=2));(ROOT/'settle_replay_v28.json').write_text(json.dumps(out,indent=2))
