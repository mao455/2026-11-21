"""Fixed-bank comparison; this does not rerun perception, search, or physics."""
from pathlib import Path
import json,sys,copy,hashlib,importlib.util
ROOT=Path(__file__).resolve().parent
LIVE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0,str(LIVE))
from contact_regions import sort_task_candidates
spec=importlib.util.spec_from_file_location('frozen_regions',ROOT/'source_v33/contact_regions.py')
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
rows=[]
for version in ['v27','v32']:
 for episode in sorted(ROOT.glob(version+'_*/episode')):
  if not (episode/'agent_trace.jsonl').exists():continue
  for line in (episode/'agent_trace.jsonl').open():
   d=json.loads(line)
   if d.get('op')!='note':continue
   plan=json.loads(d['text']).get('s5_plan')
   if not plan or not plan['candidates']:continue
   bank=plan['candidates']
   old=frozen.sort_task_candidates(copy.deepcopy(bank));new=sort_task_candidates(copy.deepcopy(bank))
   extract=lambda c:dict(id=c['meta']['candidate_id'],contacts=len(c['points']),height_m=[p[2]for p in c['points']],margin=c['meta']['task_quality']['robust']['minimum_task_margin'],coverage=c['meta'].get('closure_coverage',{}).get('minimum_fraction'))
   row=dict(episode=episode.parent.name,step=plan['step'],old=[extract(c)for c in old],new=[extract(c)for c in new])
   row['first_changed']=row['old'][0]['id']!=row['new'][0]['id'];rows.append(row)
   if row['first_changed']:print(row['episode'],row['step'],'old',row['old'][0],'new',row['new'][0],flush=True)
(ROOT/'contact_count_replay_v34.json').write_text(json.dumps(dict(scope=__doc__,source_sha256=hashlib.sha256((LIVE/'contact_regions.py').read_bytes()).hexdigest(),banks=len(rows),changed=sum(r['first_changed']for r in rows),rows=rows),indent=2)+'\n')
print('banks',len(rows),'changed',sum(r['first_changed']for r in rows))
