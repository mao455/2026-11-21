from pathlib import Path
import json,sys,subprocess,os,time
import numpy as np
M=Path(__file__).resolve().parent;S=M/'source_v40functional';sys.path.insert(0,str(S))
from hand_runtime import prepare
summary=[]
for name in ('v35init_wuji_cylinder','v35init_threefinger_15836','v35init_xhand_15836'):
 old=json.loads((M/name/'hand_model/description.json').read_text());new=prepare(old['source_urdf_path'],M/'integration_v40'/name)
 if not isinstance(new,dict):new=json.loads((M/'integration_v40'/name/'description.json').read_text())
 row=dict(case=name,defaults=[])
 for pad in new['pads']:
  cosine=float(np.dot(pad['outward_normal'],pad['closing_direction_local'])) if 'closing_direction_local'in pad else None
  assert cosine is not None
  if cosine is not None:assert cosine>.3,(name,pad['finger'],cosine)
  row['defaults'].append(dict(finger=pad['finger'],closing_cosine=cosine,point=pad['point_m']))
 if 'xhand'in name:
  for a,b in zip(old['pads'][:2],new['pads'][:2]):
   np.testing.assert_allclose(a['point_m'],b['point_m'],atol=0,rtol=0);np.testing.assert_allclose(a['outward_normal'],b['outward_normal'],atol=0,rtol=0)
 summary.append(row);print(json.dumps(row),flush=True)
(M/'integration_v40.json').write_text(json.dumps(summary,indent=2))
with (M/'tests_v40functional.log').open('w')as f:
 subprocess.run([sys.executable,'-m','unittest','discover','-s',str(S),'-p','test_*.py'],stdout=f,stderr=subprocess.STDOUT,check=True)
cmd=[sys.executable,str(M/'run_matrix.py'),'v40functional','wuji_15836','threefinger_15836','xhand_15836','wuji_cylinder','threefinger_cylinder']
env=dict(os.environ,CROSS_MATRIX_RESOURCE_AWARE='1',CROSS_MATRIX_WORKERS='1',FINGEREYE_RESOURCE_SLOTS='3',PYTHONUNBUFFERED='1')
with (M/'dispatcher_v40functional.log').open('w')as f:proc=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(M/'dispatcher_v40functional_process.json').write_text(json.dumps(dict(pid=proc.pid,command=cmd,start_unix=time.time(),scope='frozen v37 policy plus tested closing-face preference, no concurrent anatomical/video edits'),indent=2));print('dispatcher',proc.pid,flush=True)
