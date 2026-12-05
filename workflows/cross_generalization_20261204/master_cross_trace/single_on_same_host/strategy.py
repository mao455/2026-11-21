"""Transport-only adapter for the frozen pre-cross single-hand policy."""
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
