from pathlib import Path
import json,shutil,signal,psutil
ROOT=Path(__file__).resolve().parent
# Stop only this task's scheduler; preserve the running Wuji physics trial.
for process in psutil.process_iter(['pid','cmdline']):
 command=process.info['cmdline'] or []
 if len(command)>1 and Path(command[1]).name=='run_convex_queue_v2.py':
  pending=[]
  for child in process.children(recursive=True):
   try:
    args=child.cmdline()
    if any(Path(x).name=='budget_run.py' for x in args) and any('threefinger_78128_02/budget_receipt.json' in x for x in args):pending.append(child)
   except (psutil.NoSuchProcess,psutil.ZombieProcess):pass
  process.send_signal(signal.SIGTERM)
  for child in pending:
   try:child.send_signal(signal.SIGTERM)
   except psutil.NoSuchProcess:pass
  print('Stopped old scheduler; released waiting trial',process.pid,[p.pid for p in pending],flush=True)
OLD=ROOT/'source/FingerEyeLab';LAB=ROOT/'parallel_source/FingerEyeLab';E=LAB/'experiments/rax_dexbin_tinyobj'
LAB.mkdir(parents=True,exist_ok=True);E.parent.mkdir(exist_ok=True)
for name in ['assets','scripts','source']:
 path=LAB/name
 if not path.exists():path.symlink_to(OLD/name,target_is_directory=True)
other=E.parent/'rax_tinyobj_round1'
if not other.exists():other.symlink_to(OLD/'experiments/rax_tinyobj_round1',target_is_directory=True)
calibration=LAB.parent/'fingereye_camera_cfg.py'
if not calibration.exists():calibration.symlink_to(OLD.parent/'fingereye_camera_cfg.py')
shutil.copytree(OLD/'experiments/rax_dexbin_tinyobj',E,ignore=shutil.ignore_patterns('__pycache__'))
resource=E/'stage14_resources.py';text=resource.read_text();assert 'for number in range(2):' in text
text=text.replace('for number in range(2):','for number in (2, 3, 4, 0, 1):')
text=text.replace('Two process-lifetime leases, restricted to this experiment\'s simulators.','Five shared leases: four recording workers plus the existing experiment. Extra slots are preferred to preserve the original two slots when available.')
resource.write_text(text)
(ROOT/'parallel_runtime.json').write_text(json.dumps(dict(source_commit='493eb86146c',runtime=str(E),collection_workers=4,shared_simulator_limit=5,slot_order=[2,3,4,0,1],gpu_total_mib=24564,measured_gpu_per_simulator_mib=3423,unchanged=['physics','controller','evaluator','collision_audit'],changes=['generic high-resolution recorder','resource queue capacity']),indent=2)+'\n')
code=(ROOT/'run_convex_queue_v2.py').read_text().replace("ROOT/'source/FingerEyeLab/experiments/rax_dexbin_tinyobj'","ROOT/'parallel_source/FingerEyeLab/experiments/rax_dexbin_tinyobj'")
code=code.replace("str(ROOT/'convex_objects_v2.json')","str(Path(job.get('manifest',ROOT/'convex_objects_v2.json')))")
(ROOT/'parallel_trial.py').write_text(code)
print('Four-worker runtime ready; existing runtime and ongoing trial unchanged',flush=True)
