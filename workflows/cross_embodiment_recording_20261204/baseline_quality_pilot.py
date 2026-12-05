from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import parallel_trial as t
r=t.ROOT;e=r/'source/FingerEyeLab/experiments/rax_dexbin_tinyobj'
jobs=[dict(hand='wuji',object_id='d107_cylinder_28',label='slender_cylinder',case_file=str(e/'mainline/fixtures/wuji_first/cylinder_28.json'),session=str(r/'runs/baseline_wuji_cylinder_b00'),manifest=str(e/'mainline/fixtures/wuji_first/objects.json')),dict(hand='threefinger',object_id='r14_cylinder',label='slender_cylinder',case_file=str(e/'mainline/fixtures/d106/cylinder_offset/case.json'),session=str(r/'runs/baseline_threefinger_cylinder_b00'),manifest=str(e/'mainline/fixtures/wuji_first/objects.json'))]
with ThreadPoolExecutor(max_workers=2) as pool:
 rows=list(pool.map(t.run,jobs))
t.atomic(r/'baseline_quality_pilot_results.json',rows)
