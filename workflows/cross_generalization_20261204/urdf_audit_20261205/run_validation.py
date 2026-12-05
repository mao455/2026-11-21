from pathlib import Path
import sys,os,json,time,hashlib,shutil,subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
LIVE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
SRC=ROOT/'source_v14'
if not SRC.exists():shutil.copytree(LIVE,SRC,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','outputs'))
sys.path.insert(0,str(SRC));from resources import admission_slot
hashes={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest()for p in SRC.glob('*.py')}
(ROOT/'sources_v14.json').write_text(json.dumps(dict(source=str(SRC),hashes=hashes),indent=2))
old=json.loads((BASE/'other_hands_v13/sources.json').read_text())
hands=dict(xhand=str(SRC/'robots/xhand/hand.urdf'),wuji=str(SRC/'robots/wuji/hand.urdf'),threefinger=old['hands']['threefinger']['path'])
def trial(pair):
 hand,obj=pair;label=hand+'_'+obj;output=ROOT/('v14_'+label)
 with admission_slot(ROOT/('admission_'+label)):
  cmd=[sys.executable,str(SRC/'run_grasp.py'),'--robot-urdf',hands[hand],'--objects',str(BASE/'cases'/('convex_regression_objects.json'if obj=='cylinder'else'objects.json')),'--case-file',str(BASE/'cases'/f'{obj}.json'),'--output',str(output)]
  env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
  start=time.time()
  with (ROOT/('v14_'+label+'.log')).open('w')as log:
   p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
   (ROOT/('v14_'+label+'_process.json')).write_text(json.dumps(dict(pid=p.pid,command=cmd,start_unix=start)))
   code=p.wait()
  r=dict(label=label,return_code=code,elapsed_s=time.time()-start,output=str(output))
  (ROOT/('v14_'+label+'_receipt.json')).write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
with ThreadPoolExecutor(max_workers=2)as pool:list(pool.map(trial,[('threefinger','cylinder'),('wuji','56856'),('xhand','56856'),('wuji','15836')]))
