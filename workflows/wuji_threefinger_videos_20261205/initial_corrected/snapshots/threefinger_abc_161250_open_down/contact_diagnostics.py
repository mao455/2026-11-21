"""Passive all-hand/object contact sidecar. Original evaluator contacts unchanged."""
import json
import numpy as np
from pathlib import Path

def enable_native_contact_processing(env):
 """Enable the same CPU report path as IsaacLab ContactSensor, without a policy sensor.

 SimulationContext disables contact processing regardless of spawn ContactReportAPI.
 Direct tensor views do not perform ContactSensor.__init__'s explicit re-enable.
 This must run after SimulationContext construction and before sampled physics.
 """
 import carb.settings
 from pxr import PhysxSchema, UsdPhysics
 settings=carb.settings.get_settings()
 key='/physics/disableContactProcessing'
 before=bool(settings.get_as_bool(key))
 settings.set_bool(key,False)
 if settings.get_as_bool(key):
  raise RuntimeError('PhysX CPU native contact processing could not be enabled')
 stage=env.sim.stage
 bodies=[]
 for name in env.hand.body_names:
  path='/World/envs/env_0/Robot/'+name
  prim=stage.GetPrimAtPath(path)
  if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
   raise RuntimeError('Contact diagnostic body is not a live rigid body: '+path)
  if not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
   raise RuntimeError('Contact diagnostic body lacks spawn ContactReportAPI: '+path)
  api=PhysxSchema.PhysxContactReportAPI.Get(stage,path)
  threshold=api.GetThresholdAttr().Get()
  if threshold is None or float(threshold)!=0.:
   raise RuntimeError('Contact report threshold must be zero: '+path)
  bodies.append(dict(path=path,rigid_body_api=True,contact_report_api=True,threshold_n=float(threshold)))
 return dict(setting=key,before=before,after=False,rigid_bodies=bodies,
             enable_source='same setting as IsaacLab ContactSensor.__init__; direct tensor views need explicit enable',
             physics_change='CPU contact report processing only; solver, geometry, forces and evaluator code untouched',
             capture_validation='independent horizontal and tilted fixture passed normal positions and aggregate vectors; raw friction anchors failed 0.5mm spatial gate; finite-pad tangential attribution unvalidated')

def install(out):
 import diagnostics
 original=diagnostics.Contacts
 class AuditedContacts(original):
  def __init__(self,env):
   native_setup=enable_native_contact_processing(env)
   (Path(out)/'native_contact_capture_setup.json').write_text(json.dumps(native_setup,indent=2))
   from hand_runtime import selected, HandDescription
   hand=selected()
   if hand is None:
    super().__init__(env)
   else:
    model=HandDescription(hand['urdf_path'],joint_names=hand['joint_names'],base_joint_names=hand['base_joint_names'])
    self.names=sorted({entry['link'] for entry in model.collision_meshes}&set(env.hand.body_names))
    if not self.names:raise RuntimeError('Selected hand has no physical contact bodies')
    self.views={name:env.hand._physics_sim_view.create_rigid_contact_view(
     '/World/envs/env_0/Robot/'+name,['/World/envs/env_0/Object'],max_contact_data_count=256) for name in self.names}
   # The original per-body evaluator contact query already covers every digit.
  def read(self,dt):
   return super().read(dt)
 diagnostics.Contacts=AuditedContacts
