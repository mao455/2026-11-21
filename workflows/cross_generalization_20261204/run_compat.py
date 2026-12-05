from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,time,subprocess,os,signal
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'compat_only'
sys.path.insert(0,str(SOURCE))
from resources import admission_slot
STATE=ROOT.parent/'cross_embodiment_recording_20261204/camera_collection_state.json'

def trial(name):
    output=ROOT/('compat_xhand_'+name)
    with admission_slot(ROOT/('admission_'+name)):
        args=[sys.executable,str(SOURCE/'run_grasp.py'),'--robot-urdf',str(SOURCE/'robots/xhand/hand.urdf'),'--objects',str(ROOT/'cases/objects.json'),'--case-file',str(ROOT/'cases'/f'{name}.json'),'--output',str(output)]
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
        start=time.time()
        with (ROOT/f'compat_xhand_{name}.log').open('w') as log:
            process=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            try:code=process.wait(timeout=2400)
            except subprocess.TimeoutExpired:
                import psutil
                descendants=psutil.Process(process.pid).children(recursive=True)
                for p in reversed(descendants):
                    try:p.terminate()
                    except psutil.NoSuchProcess:pass
                process.terminate();_,alive=psutil.wait_procs(descendants,timeout=10)
                for p in alive:
                    try:p.kill()
                    except psutil.NoSuchProcess:pass
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                code=124
        result=dict(object_id=name,return_code=code,wall_s=time.time()-start,output=str(output))
        (ROOT/f'compat_xhand_{name}_receipt.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)

with ThreadPoolExecutor(max_workers=2) as pool:
    while True:
        state=json.loads(STATE.read_text())
        if state['status']!='running' or (max(state['counts'].values())>=10 and len(state['active'])<=1):break
        time.sleep(10)
    first=pool.submit(trial,'56856')
    while json.loads(STATE.read_text())['status']=='running':time.sleep(10)
    second=pool.submit(trial,'15836')
    first.result();second.result()
