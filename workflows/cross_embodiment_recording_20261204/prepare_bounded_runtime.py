from pathlib import Path
import json,shutil
R=Path(__file__).resolve().parent
old=R/'source/FingerEyeLab';lab=R/'bounded_source/FingerEyeLab';e=lab/'experiments/rax_dexbin_tinyobj'
lab.mkdir(parents=True,exist_ok=True);e.parent.mkdir(exist_ok=True)
for name in ['assets','scripts','source']:
 p=lab/name
 if not p.exists():p.symlink_to(old/name,target_is_directory=True)
p=e.parent/'rax_tinyobj_round1'
if not p.exists():p.symlink_to(old/'experiments/rax_tinyobj_round1',target_is_directory=True)
p=lab.parent/'fingereye_camera_cfg.py'
if not p.exists():p.symlink_to(old.parent/'fingereye_camera_cfg.py')
shutil.copytree(old/'experiments/rax_dexbin_tinyobj',e,ignore=shutil.ignore_patterns('__pycache__'))
resource=e/'stage14_resources.py'
s=resource.read_text().replace('import fcntl,json,os,time','import fcntl,json,os,time,subprocess')
s=s.replace('    started=time.perf_counter()','    started=time.perf_counter()')
s=s.replace('        yield record','''        if kind == 'admission':
            while True:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=10).strip().splitlines()[0]
                used,temp,power=[float(x.strip()) for x in raw.split(',')]
                available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
                health=dict(gpu_used_mib=used,gpu_temperature_c=temp,gpu_power_w=power,ram_available_gib=available/2**30,checked_unix=time.time())
                allowed=used<=8192 and temp<76 and power<300 and available>=18*2**30
                health['admitted']=allowed
                (Path(output)/'admission_health.json').write_text(json.dumps(health,indent=2))
                if allowed:break
                time.sleep(5)
        yield record''')
resource.write_text(s)
code=(R/'parallel_trial.py').read_text().replace("ROOT/'parallel_source/FingerEyeLab/experiments/rax_dexbin_tinyobj'","ROOT/'bounded_source/FingerEyeLab/experiments/rax_dexbin_tinyobj'")
code=code.replace("passed=(rc==0 and", "passed=(result.get('success') is True and result.get('evaluator_and_adapter_unchanged') is True and rc==0 and")
(R/'bounded_trial.py').write_text(code)
(R/'bounded_runtime.json').write_text(json.dumps(dict(workers=2,shared_simulator_slots=[0,1],runtime=str(e),admission_limits=dict(gpu_used_mib=8192,gpu_temperature_c=76,gpu_power_w=300,minimum_available_ram_gib=18),expected_peak_gpu_mib=10000,controller_unchanged=True,evaluator_unchanged=True,physics_unchanged=True,reason='Conservative resource limits requested after host restart'),indent=2)+'\n')
print('Prepared isolated two-worker runtime with resource admission checks')
