from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import rerecord_trial as t
R=t.ROOT;OLD=R/'source/FingerEyeLab/experiments/rax_dexbin_tinyobj'
(R/'rerecord_cases').mkdir(exist_ok=True)
jobs=[]
for h in ['wuji','threefinger']:
 original=OLD/('mainline/fixtures/wuji_first/cylinder_28.json' if h=='wuji' else 'mainline/fixtures/d106/cylinder_offset/case.json')
 case=json.loads(original.read_text());case={k:v for k,v in case.items() if 'reference' not in k}
 cp=R/'rerecord_cases'/f'{h}_cylinder.json';t.atomic(cp,case)
 jobs.append(dict(hand=h,object_id=case['object_id'],label='slender_cylinder',case_file=str(cp),manifest=str(OLD/'mainline/fixtures/wuji_first/objects.json'),controller=str(R/'rerecord_controllers'/f'{h}_commands.py'),session=str(R/'runs'/f'rerecord_{h}_cylinder_p00'),recording_method='fresh physical command re-execution from an open pregrasp state'))
t.atomic(R/'rerecord_pilot_jobs.json',jobs)
with ThreadPoolExecutor(max_workers=2) as pool:
 rows=list(pool.map(t.run,jobs))
t.atomic(R/'rerecord_pilot_results.json',rows)
