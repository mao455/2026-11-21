from pathlib import Path
import os,sys,time,json,subprocess
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'cross_v12'))
from resources import admission_slot
# Preserve admission priority of the two requested native cases.
while not (ROOT/'cross_v12_56856_process.json').exists():time.sleep(1)
label='cross_v12_cylinder_correct_manifest';source=ROOT/'cross_v12';output=ROOT/label
with admission_slot(ROOT/(label+'_admission')):
 args=[sys.executable,str(source/'run_grasp.py'),'--robot-urdf',str(source/'robots/xhand/hand.urdf'),'--objects',str(ROOT.parent/'cases/convex_regression_objects.json'),'--case-file',str(ROOT.parent/'cases/cylinder.json'),'--output',str(output)]
 start=time.time()
 with (ROOT/(label+'.log')).open('w') as log:
  process=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),start_new_session=True)
  (ROOT/(label+'_process.json')).write_text(json.dumps(dict(pid=process.pid,command=args)))
  code=process.wait()
 receipt=dict(return_code=code,wall_s=time.time()-start,output=str(output),manifest=str(ROOT.parent/'cases/convex_regression_objects.json'))
 (ROOT/(label+'_receipt.json')).write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
