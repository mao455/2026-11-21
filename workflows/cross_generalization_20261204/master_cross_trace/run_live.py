from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,subprocess,os,json,time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'cross_v11'))
from resources import admission_slot

def trial(label,obj):
 source=ROOT/label
 output=ROOT/(label+'_'+obj)
 with admission_slot(ROOT/(label+'_'+obj+'_admission')):
  args=[sys.executable,str(source/'run_grasp.py'),'--robot-urdf',str(source/'robots/xhand/hand.urdf'),'--objects',str(ROOT.parent/'cases/objects.json'),'--case-file',str(ROOT.parent/'cases'/f'{obj}.json'),'--output',str(output)]
  start=time.time()
  with (ROOT/(label+'_'+obj+'.log')).open('w') as log:
   p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),start_new_session=True)
   (ROOT/(label+'_'+obj+'_process.json')).write_text(json.dumps(dict(pid=p.pid,command=args)))
   code=p.wait()
  result=dict(label=label,object=obj,return_code=code,wall_s=time.time()-start,output=str(output))
  (ROOT/(label+'_'+obj+'_receipt.json')).write_text(json.dumps(result,indent=2))
  print(json.dumps(result),flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
 futures=[pool.submit(trial,label,sys.argv[1])for label in ('single_on_same_host','cross_v11')]
 for f in futures:f.result()
