from pathlib import Path
import hashlib,shutil,subprocess,json,py_compile,time
ROOT=Path(__file__).resolve().parent
LIVE=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
def snapshot(label):
 target=ROOT/'snapshots'/label
 before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in LIVE.glob('*.py')}
 shutil.copytree(LIVE,target,symlinks=False,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','outputs','.git'))
 after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in LIVE.glob('*.py')}
 copied={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.glob('*.py')}
 if before!=after or copied!=before:raise RuntimeError('Live source changed during snapshot; retry with a consistent version')
 patch=ROOT/'recording_current.patch'
 result=subprocess.run(['patch','--batch','--fuzz=0','-p0','-i',str(patch)],cwd=target,text=True,capture_output=True)
 if result.returncode:raise RuntimeError('Latest source requires recording adapter refresh: '+result.stdout+result.stderr)
 resource=target/'resources.py'
 resource_text=resource.read_text()
 if 'range(slots)' in resource_text:resource_text=resource_text.replace('range(slots)','range(2,6)')
 elif 'range(2)' in resource_text:resource_text=resource_text.replace('range(2)','range(2,6)')
 else:raise RuntimeError('New resource API requires adapter refresh')
 resource.write_text(resource_text)
 for name in ['recording.py','sim_backend.py','contact_diagnostics.py','resources.py']:py_compile.compile(str(target/name),doraise=True)
 for name in ['strategy.py','run_grasp.py','contact_regions.py','evaluator.py','simulator.py','diagnostics.py']:
  assert hashlib.sha256((target/name).read_bytes()).hexdigest()==before[name],name
 (target/'recording_provenance.json').write_text(json.dumps({'live_source':str(LIVE),'snapshot_unix':time.time(),'live_hashes':before,'unmodified_strategy_and_contact_selection':True,'contact_mode':'auto','adapter_patch':str(ROOT/'recording_current.patch')},indent=2))
 return target
if __name__=='__main__':print(snapshot('bootstrap'))
