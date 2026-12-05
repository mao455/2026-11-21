from pathlib import Path
import sys,os,json,time,hashlib,shutil,subprocess,argparse,fcntl
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
LIVE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
p=argparse.ArgumentParser();p.add_argument('version');p.add_argument('cases',nargs='+');a=p.parse_args();SRC=ROOT/('source_'+a.version)
if not SRC.exists():shutil.copytree(LIVE,SRC,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','outputs'))
sys.path.insert(0,str(SRC));from resources import admission_slot
hashes={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest()for p in SRC.glob('*.py')}
(ROOT/('sources_'+a.version+'.json')).write_text(json.dumps(dict(source=str(SRC),hashes=hashes),indent=2))
old=json.loads((BASE/'other_hands_v13/sources.json').read_text());hands=dict(xhand=str(SRC/'robots/xhand/hand.urdf'),wuji=str(SRC/'robots/wuji/hand.urdf'),threefinger=old['hands']['threefinger']['path'])
def recording_or_full():
 if os.environ.get('CROSS_MATRIX_RESOURCE_AWARE')=='1':
  from matrix_capacity import capacity
  status=capacity()
  (ROOT/('capacity_'+a.version+'.json')).write_text(json.dumps(dict(unix=time.time(),**status),indent=2))
  return not status['ready']
 return False

from contextlib import contextmanager
@contextmanager
def matrix_slot(output):
 # One validation backend across all our dispatchers, including startup.
 # Checking nvidia-smi alone races before a new backend allocates its memory.
 with open('/tmp/fingereye_cross_matrix_validation.lock','a+') as reservation:
  while True:
   try:fcntl.flock(reservation,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:time.sleep(1)
  try:
   while True:
    if recording_or_full():time.sleep(1);continue
    with admission_slot(output) as lease:
     if recording_or_full():continue
     yield lease
     return
  finally:fcntl.flock(reservation,fcntl.LOCK_UN)

def trial(label):
 hand,obj=label.split('_',1);output=ROOT/(a.version+'_'+label)
 if (ROOT/(a.version+'_'+label+'_receipt.json')).exists():return
 queued=time.time()
 if (ROOT/('stop_'+a.version)).exists():return
 while recording_or_full():
  if (ROOT/('stop_'+a.version)).exists():return
  time.sleep(1)
 with matrix_slot(ROOT/('admission_'+a.version+'_'+label)):
  if (ROOT/('stop_'+a.version)).exists():return
  manifest=BASE/'cases'/('convex_regression_objects.json'if obj=='cylinder'else'objects.json')
  case=BASE/'cases'/f'{obj}.json'
  if (ROOT/'cases'/f'{obj}.json').exists():manifest=ROOT/'cases/objects.json';case=ROOT/'cases'/f'{obj}.json'
  cmd=[sys.executable,str(SRC/'run_grasp.py'),'--robot-urdf',hands[hand],'--objects',str(manifest),'--case-file',str(case),'--output',str(output)]
  env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
  start=time.time()
  with (ROOT/(a.version+'_'+label+'.log')).open('w')as log:
   proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
   (ROOT/(a.version+'_'+label+'_process.json')).write_text(json.dumps(dict(pid=proc.pid,command=cmd,start_unix=start,queue_s=start-queued)))
   code=proc.wait()
  r=dict(label=label,version=a.version,return_code=code,elapsed_s=time.time()-start,output=str(output),queue_s=start-queued)
  (ROOT/(a.version+'_'+label+'_receipt.json')).write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
workers=max(1,min(2,int(os.environ.get('CROSS_MATRIX_WORKERS','2'))))
with ThreadPoolExecutor(max_workers=workers)as pool:list(pool.map(trial,a.cases))
