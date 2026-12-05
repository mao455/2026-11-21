from pathlib import Path
import shutil, subprocess, json, hashlib
root=Path(__file__).resolve().parent
source=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
repo=Path('/home/CNS2025331827/docs/grasp_small_obj')
for label in ('cross_v11','single_on_same_host'):
 destination=root/label
 shutil.copytree(source,destination,ignore=shutil.ignore_patterns('outputs','__pycache__','*.pyc'))
 if label=='single_on_same_host':
  shutil.copy2(root/'single_before_cross/strategy.py',destination/'single_reference.py')
  data=subprocess.check_output(['git','show','c559413a0e0:FingerEyeLab/experiments/rax_dexbin_tinyobj/general_grasp_contacts.py'],cwd=repo)
  (destination/'general_grasp_contacts.py').write_bytes(data)
  host=destination/'host.py'
  host.write_text(host.read_text().replace("POLICY_MODULES=[", "POLICY_MODULES=['single_reference.py','general_grasp_contacts.py',",1))
  (destination/'strategy.py').write_text('''"""Transport-only adapter for the frozen pre-cross single-hand policy."""
import copy
import single_reference as reference

class Context:
    def __init__(self,ctx):
        self.ctx=ctx
        self.robot_description=copy.deepcopy(ctx.robot_description)
        self.aliases={f'{digit}_{view}':f'{digit}_fingereye_camera_{view}_joint'
                      for digit in ('index','thumb') for view in ('front1','front2','back')}
        calibration=ctx.robot_description['fingereye_calibration']
        self.robot_description['fingereye_calibration']={old:calibration[new]
            for old,new in self.aliases.items()}
    def convert(self,obs):
        obs=dict(obs)
        obs['fingereye']={old:obs['fingereye'][new] for old,new in self.aliases.items()}
        return obs
    def observe(self):return self.convert(self.ctx.observe())
    def step(self,*a,**kw):return self.convert(self.ctx.step(*a,**kw))
    def note(self,text):return self.ctx.note(text)

def main(ctx):
    assert tuple(ctx.robot_description['joint_names'])==tuple(reference.NAMES)
    reference.URDF=ctx.robot_description['urdf_path']
    return reference.main(Context(ctx))
''')
 rows={str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.rglob('*.py')}
 (root/(label+'_sources.json')).write_text(json.dumps(rows,indent=2))
 print(label,len(rows),rows['strategy.py'])
