from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,subprocess,os,json,time,hashlib
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'master_cross_trace/cross_v12'
sys.path.insert(0,str(SOURCE))
from resources import admission_slot
HANDS={'wuji':SOURCE/'robots/wuji/hand.urdf','threefinger':Path('/home/CNS2025331827/docs/urdf_整手总装-1113-带相机-修正零位与限位.SLDASM/urdf/urdf_整手总装-1113-带相机-修正零位与限位.SLDASM.urdf')}
SHA='cff380547c1fc2a78b377aaf3ddd5522d6ad2121a515d81d81b06cd8d2b8c402'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(SOURCE/'strategy.py')==SHA
for p in HANDS.values():assert p.is_file(),p
(ROOT/'sources.json').write_text(json.dumps(dict(source=str(SOURCE),strategy_sha256=SHA,hands={h:dict(path=str(p),sha256=sha(p)) for h,p in HANDS.items()}),indent=2))
def trial(hand,obj):
 label=hand+'_'+obj;output=ROOT/label
 manifest=ROOT.parent/'cases'/('convex_regression_objects.json' if obj=='cylinder' else 'objects.json')
 case=ROOT.parent/'cases'/f'{obj}.json'
 queued=time.time()
 with admission_slot(ROOT/(label+'_admission')):
  assert sha(SOURCE/'strategy.py')==SHA
  args=[sys.executable,str(SOURCE/'run_grasp.py'),'--robot-urdf',str(HANDS[hand]),'--objects',str(manifest),'--case-file',str(case),'--output',str(output)]
  start=time.time()
  with (ROOT/(label+'.log')).open('w') as log:
   proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),start_new_session=True)
   (ROOT/(label+'_process.json')).write_text(json.dumps(dict(pid=proc.pid,command=args,start_unix=start,queue_wait_s=start-queued)))
   code=proc.wait()
  result=dict(hand=hand,object=obj,return_code=code,wall_s=time.time()-start,queue_wait_s=start-queued,output=str(output),objects=str(manifest),case_file=str(case),strategy_sha256=SHA)
  (ROOT/(label+'_receipt.json')).write_text(json.dumps(result,indent=2))
  print(json.dumps(result),flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
 futures=[pool.submit(trial,hand,obj)for obj in ('15836','56856','cylinder') for hand in ('wuji','threefinger')]
 for f in futures:f.result()
assert sha(SOURCE/'strategy.py')==SHA
