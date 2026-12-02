"""RGB local planning, followed by an encoder-only, bounded position controller.

No object identity, simulator state, native contacts or image reads occur in
BlindGrasp. All geometry is frozen in WORLD coordinates, never carried by hand.
"""
import copy
import time
from collections import deque
import numpy as np

VERSION = 'two_stage_blind_v11_six_camera_budget'
PARAMETERS = dict(step_m=.0001, preload_m=.003, side_uncertainty_m=.0015,
                  window_ticks=6, minimum_requested_m=.00006,
                  stalled_ratio=.40, residual_m=.00015, speed_m_s=.0006,
                  contact_persistence=2, settle_ticks=12,
                  lift_step_m=.00005, hold_ticks=60, maximum_close_ticks=240,
                  resistance_retention=.60, maximum_reloads=40)


class BlindContext:
    """Bypass the camera inbox and enforce a worker-interface input allowlist."""
    def __init__(self, visual):
        self.visual = visual
        self.raw = visual.ctx
        self.robot_description = visual.robot_description
        self.raw.set_visual_input(False)

    def step(self, q, steps=6, phase='blind'):
        return self.raw.step(q, steps, phase)

    def observe(self):
        return self.raw.observe()

    def note(self, text):
        self.raw.note(text)


class BlindGrasp:
    def __init__(self, api, s):
        self.a, self.s, self.r = api, s, s['robot']
        self.visual_ctx = s['ctx']
        self.c = copy.deepcopy(s['c'])
        self.freeze_step = int(s['obs']['step'])
        self.start_q = np.asarray(s['obs']['actual_q']).copy()
        self.rotation = self.r.fk(self.start_q)[self.r.palm_link][:3,:3].copy()
        self.direction = np.asarray(self.c['inward']) @ self.rotation
        self.n = len(self.direction)
        self.offset = np.zeros(self.n)
        self.contact = np.zeros(self.n, bool)
        self.contact_step = [None]*self.n
        self.persistence = np.zeros(self.n, int)
        self.history = deque(maxlen=PARAMETERS['window_ticks'])
        self.ticks = 0
        self.timings = []
        self.trial_count = 0
        self.close_started = False
        self.image_load_attempts = []
        self.free_ratios = [[] for _ in range(self.n)]
        # Copy all geometry before closing the interface, and discard the
        # mutable image/reconstruction/LK caches for this grasp.
        self.frozen_info = copy.deepcopy(s['info'])
        self.frozen_points = np.asarray(self.c['points']).copy()
        self.note('freeze', dict(step=self.freeze_step, version=VERSION,
            parameters=PARAMETERS, reference_frame='world, static until release',
            actual_q=self.start_q.tolist(), command_q=s['last'].tolist(),
            points_world_m=self.frozen_points.tolist(), inward_world=self.c['inward'].tolist(),
            surface_source=self.c['meta'].get('surface_provenance'),
            candidate_meta=self.c['meta'], info_center=np.asarray(s['info']['center']).tolist(),
            contact_surface=s['info'].get('contact_surface'),
            rgb_local_patches=s['info'].get('rgb_local_patches', []),
            local_rgb_evidence=getattr(s['volume'],'local_rgb_report',None),
            last_exposure_step=s['obs']['image_state']['step'],
            selected_patches=self.r.selected_patches,
            proprioception_hz=20, command_hz=20, physics_hz=120))
        s['ctx'] = BlindContext(self.visual_ctx)
        s['obs'] = s['ctx'].observe()
        s.pop('motion_feedback', None)
        s['volume'].reset_fusion()
        s['volume'].last_frames = None
        self.numpy_load = np.load
        def reject_image_load(path,*args,**kwargs):
            self.image_load_attempts.append(str(path))
            raise RuntimeError('visual model frozen: np.load forbidden until full release')
        np.load = reject_image_load
        self.previous_q = np.asarray(s['obs']['actual_q']).copy()
        self.previous_u = s['last'].copy()
        self.start_local = self.local(self.previous_q)
        self.start_z = float(s['last'][self.r.base_indices[2]])

    def note(self, kind, value):
        self.a['s5_note'](self.s['ctx'], 'blind_'+kind, value)

    def local(self, q):
        palm = self.r.fk(np.asarray(q))[self.r.palm_link]
        return (self.r.tips(np.asarray(q))[0]-palm[:3,3]) @ palm[:3,:3]

    def sample(self):
        s, r = self.s, self.r
        q = np.asarray(s['obs']['actual_q']); u = np.asarray(s['last'])
        p = self.local(q); target = self.local(u)
        command = np.sum((target-self.local(self.previous_u))*self.direction,axis=1)
        actual = np.sum((p-self.local(self.previous_q))*self.direction,axis=1)
        residual = np.sum((target-p)*self.direction,axis=1)
        # Frozen WORLD sidewall distance is only a prior during closure. It
        # cannot be interpreted as a measurement of object motion during lift.
        world = r.tips(q)[0]
        gap = np.sum((self.frozen_points-world)*np.asarray(self.c['inward']),axis=1)
        vel = np.asarray(s['obs']['actual_qvel'])
        eps = .0001
        speed = np.sum((self.local(q+eps*vel)-p)*self.direction,axis=1)/eps
        self.history.append((command,actual))
        requested = np.sum([v[0] for v in self.history],axis=0)
        measured = np.sum([v[1] for v in self.history],axis=0)
        ratio = measured/np.maximum(requested,1e-8)
        inferred = (requested>PARAMETERS['minimum_requested_m']) & (ratio<PARAMETERS['stalled_ratio'])
        inferred &= residual>PARAMETERS['residual_m']
        inferred &= abs(speed)<PARAMETERS['speed_m_s']
        inferred &= gap<PARAMETERS['side_uncertainty_m']
        for k in range(self.n):
            if gap[k]>.002 and command[k]>.00002:
                self.free_ratios[k].append(float(actual[k]/command[k]))
            self.persistence[k] = self.persistence[k]+1 if inferred[k] else 0
            if self.persistence[k]>=PARAMETERS['contact_persistence'] and not self.contact[k]:
                self.contact[k] = True
                self.contact_step[k] = int(s['obs']['step'])
                self.note('presumed_contact',dict(step=s['obs']['step'],finger=r.finger_names[k],
                    gap_prior_m=float(gap[k]),requested_window_m=float(requested[k]),
                    measured_window_m=float(measured[k]),residual_m=float(residual[k]),
                    ratio=float(ratio[k]),speed_m_s=float(speed[k]),offset_m=float(self.offset[k]),
                    force_known=False))
        row=dict(step=s['obs']['step'],time_s=s['obs']['time_s'],
            actual_q=q.tolist(),actual_qvel=vel.tolist(),command_q=u.tolist(),
            pad_world_m=world.tolist(),pad_palm_m=p.tolist(),
            command_inward_m=command.tolist(),actual_inward_m=actual.tolist(),
            requested_window_m=requested.tolist(),actual_window_m=measured.tolist(),
            remaining_target_inward_m=residual.tolist(),inward_speed_m_s=speed.tolist(),
            static_sidewall_gap_prior_m=gap.tolist(),presumed_contact=self.contact.tolist(),
            offset_m=self.offset.tolist(),remaining_m=(self.a['S5_CAP']-self.offset).tolist())
        self.note('sample',row)
        self.latest_sample=row
        self.previous_q, self.previous_u = q.copy(), u.copy()
        return row

    def step(self, target, phase='blind_close', samples=1):
        s = self.s
        target=np.asarray(target)
        if not self.r.grasp_posture(target)['passed']:
            return False
        # Same original whole-hand command geometry and rate/encoder gates.
        nodes=[(target,6,phase)]
        audit=self.a['_s12_path_gate'](self.r,s['checker'],s['last'],nodes,object_check=False)
        if not audit['passed']:
            self.note('unexecuted',dict(step=s['obs']['step'],phase=phase,audit=audit))
            return False
        for _ in range(samples):
            t=time.perf_counter()
            self.a['dispatch_checked_step'](s,target,6,phase)
            if phase=='blind_close' and not self.close_started:
                self.close_started=True
                s['actual_grasps']=s.get('actual_grasps',0)+1;s['attempt']=s['actual_grasps']
                s.pop('s13_pending_grasp',None)
                self.note('grasp_dispatched',dict(step=s['obs']['step'],attempt=s['attempt']))
            self.sample()
            self.timings.append(time.perf_counter()-t)
            self.ticks+=1
        return True

    def advance(self, k, amount):
        k=int(k)
        from digit_motion import correction, PARAMETERS as feedback_parameters
        s=self.s
        amount=min(amount,self.a['S5_CAP']-self.offset[k])
        if amount<1e-7:return False
        old=feedback_parameters['advance_m'];feedback_parameters['advance_m']=amount
        s['squeeze']=self.offset.copy()
        try:target,report=correction(self.a,s,k)
        finally:feedback_parameters['advance_m']=old
        self.note('request',dict(step=s['obs']['step'],**report))
        if target is None:
            self.note('unexecuted',dict(step=s['obs']['step'],reason='candidate_guard',**report))
            return False
        before=self.offset.copy()
        self.offset[k]+=amount
        if not self.step(target,'blind_close' if not self.contact.all() else 'blind_preload'):
            self.offset=before;return False
        s['squeeze']=self.offset.copy()
        return True

    def close(self):
        s=self.s;r=self.r
        for target,n,_ in self.c.get('blind_final_approach',[]):
            for _ in range(n//6):
                if not self.step(target,'blind_approach'):return 'final_approach_refused'
        self.start_z=float(s['last'][r.base_indices[2]])
        # The frozen approach can still contain a coupled, checked final
        # descent. It is executed with no RGB access after the freeze.
        for target,n,_ in self.c.get('close_route',[]):
            for _ in range(n//6):
                if not self.step(target):return 'final_approach_refused'
        nodes,amount,audit=self.a['_s5_initial_close_motion'](r,s['checker'],s['last'],self.c['q'],self.c['points'],self.c['inward'])
        self.note('initial_path',audit)
        if not audit['passed']:return 'initial_close_refused'
        for target,n,_ in nodes:
            for _ in range(n//6):
                q=np.asarray(target).copy()
                for k,f in enumerate(r.finger_names):
                    if self.contact[k]:
                        ids=r.description.finger_joint_indices[f];q[ids]=s['last'][ids]
                if not self.step(q):return 'initial_close_refused'
        # This amount is the same original nominal-bias accounting convention.
        self.offset[:]=amount;s['squeeze']=self.offset.copy()
        blocked=np.zeros(self.n,int)
        for cycle in range(PARAMETERS['maximum_close_ticks']):
            if self.contact.all():break
            moved=False
            for k in range(self.n):
                if self.contact[k] or blocked[k]>=2:continue
                if self.advance(k,PARAMETERS['step_m']):moved=True
                else:blocked[k]+=1
            if not self.step(s['last'],'blind_settle',samples=2):return 'settle_refused'
            if not moved and np.all(self.contact|(blocked>=2)):
                return 'legal_inward_travel_exhausted_before_bilateral'
        if not self.contact.all():return 'closure_window_exhausted'
        # Contact is an encoder hypothesis. A bounded extra target applies
        # preload while allowing persistent compliant target residuals.
        preload=np.zeros(self.n)
        for _ in range(int(np.ceil(PARAMETERS['preload_m']/PARAMETERS['step_m']))):
            for k in range(self.n):
                if self.advance(k,PARAMETERS['step_m']):preload[k]+=PARAMETERS['step_m']
            self.step(s['last'],'blind_preload_settle',samples=2)
        self.step(s['last'],'blind_preload_settle',samples=PARAMETERS['settle_ticks'])
        self.preload_residual=np.maximum(np.asarray(self.latest_sample['remaining_target_inward_m']),PARAMETERS['residual_m'])
        self.note('loaded',dict(step=s['obs']['step'],preload_requested_m=preload.tolist(),
            offset_m=self.offset.tolist(),actual_advance_palm_m=np.sum((self.local(np.asarray(s['obs']['actual_q']))-self.start_local)*self.direction,axis=1).tolist(),
            contact_step=self.contact_step,force_known=False))
        self.a['_s5_record_closure_reference'](s)
        return None

    def lift(self):
        s=self.s;z=self.r.base_indices[2]
        origin=float(s['last'][z]);self.trial_count+=1
        reloads=0
        def preserve_resistance():
            nonlocal reloads
            residual=np.asarray(self.latest_sample['remaining_target_inward_m'])
            low=residual<np.maximum(PARAMETERS['residual_m'],self.preload_residual*PARAMETERS['resistance_retention'])
            if not low.any():return True
            self.note('lift_pause',dict(step=s['obs']['step'],reason='encoder_resistance_decreased',
                residual_m=residual.tolist(),loaded_residual_m=self.preload_residual.tolist(),
                affected=low.tolist(),palm_target_z_m=float(s['last'][z])))
            for _ in range(12):
                moved=False
                for k in np.flatnonzero(low):
                    if reloads>=PARAMETERS['maximum_reloads']:return False
                    if self.advance(k,PARAMETERS['step_m']):moved=True;reloads+=1
                self.step(s['last'],'blind_reload_wait',samples=2)
                residual=np.asarray(self.latest_sample['remaining_target_inward_m'])
                low=residual<np.maximum(PARAMETERS['residual_m'],self.preload_residual*PARAMETERS['resistance_retention'])
                if not low.any():return True
                if not moved:return False
            return False
        for height in (.003,.03):
            end=origin+height
            while s['last'][z]<end-1e-8:
                if not preserve_resistance():return 'persistent_free_follow_or_legal_feed_exhausted'
                q=s['last'].copy();q[z]=min(end,q[z]+PARAMETERS['lift_step_m'])
                if not self.step(q,'blind_lift'):return 'lift_guard'
            for _ in range(8 if height<.01 else PARAMETERS['hold_ticks']):
                if not preserve_resistance():return 'persistent_free_follow_or_legal_feed_exhausted'
                if not self.step(s['last'],'blind_hold'):return 'hold_guard'
        return None

    def release(self):
        """Lower and open with vision off; re-enable only after full retreat."""
        s=self.s;r=self.r;z=r.base_indices[2]
        # Free-follow evidence triggered this exit. Unload the inward targets
        # at the current altitude before lowering; otherwise the shrinking
        # residual can turn a downward command into excessive side intrusion.
        opened=np.clip(self.start_q,self.r.lo+1e-7,self.r.hi-1e-7);opened[z]=s['last'][z]
        for node,n,_ in self.a['smooth_segment'](s['last'].copy(),opened,120,'blind_open'):
            for _ in range(n//6):
                if not self.step(node,'blind_open'):return False
        # The next observation path excludes the full public search volume.
        # Use the frozen domain and robot FK, never a new image/object truth.
        safe_z=float(s['volume'].axes[2][-1]+s['volume'].resolution/2+.00065)
        commanded_low=float(r.vertices(r.fk(s['last']))[:,2].min())
        rise=max(.025,safe_z+.003-commanded_low)
        self.note('retreat_clearance',dict(step=s['obs']['step'],frozen_domain_minimum_z_m=safe_z,
            commanded_hand_minimum_z_m=commanded_low,requested_rise_m=rise))
        raised=s['last'].copy();raised[z]+=rise
        for node,n,_ in self.a['smooth_segment'](s['last'].copy(),raised,120,'blind_retreat'):
            for _ in range(n//6):
                if not self.step(node,'blind_retreat'):return False
        return True

    def finish(self, reason):
        raw=self.s['ctx'].raw
        self.note('audit',dict(step=self.s['obs']['step'],freeze_step=self.freeze_step,
            reason=reason,presumed_contact_steps=self.contact_step,remaining_m=(self.a['S5_CAP']-self.offset).tolist(),
            visual_reads_after_switch=len(self.image_load_attempts),image_load_attempts=self.image_load_attempts,
            filtered_responses=raw.visual_dropped_responses,
            input_keys=list(self.s['obs']),trial_lifts=self.trial_count,
            fresh_proprio_samples=self.ticks,command_hz=20,proprio_hz=20,
            repeated_solver_samples=0,free_tracking_ratios=self.free_ratios,
            wall_per_tick_s=dict(mean=float(np.mean(self.timings)) if self.timings else 0.,
                maximum=max(self.timings,default=0.))))


def prepare(api,s):
    """Use the original search/path gates; freeze before the final descent.

    The visual model is deliberately not refreshed by the old visual load
    monitor after this checkpoint. The final segment belongs to blind control.
    """
    while time.process_time()<540 and s['obs']['step']<20000:
        if not s.get('candidate_pool'):
            if not api['s5_plan'](s,api['S5_AXIS'] if not s['actual_grasps'] else 'previous_orthogonal'):
                continue
        elif not api['s99_next_candidate'](s):continue
        prefix=s['c']['prefix'];total=sum(n for _,n,p in prefix if p=='descend')
        descended=0;stopped=False
        for index,(q,n,phase) in enumerate(prefix):
            if phase in ('close','probe_hold'):break
            if phase=='descend' and descended>=.85*total:
                s['c']['blind_final_approach']=[r for r in prefix[index:] if r[2]not in('close','probe_hold')]
                stopped=True;break
            audit=api['s5_approach_edge'](s,q,n,phase)
            if not audit['passed']:
                api['s99_refuse_candidate'](s,'stage1_current_edge',detail=audit);break
            api['s5_step'](s,q,n,'s5_'+phase,object_check=True)
            if phase=='descend':descended+=n
        else:stopped=True
        if stopped or descended>=total:
            if time.process_time()>560:
                api['s13_log'](s,'stopped',reason='two_stage_visual_cpu_reserve')
                return False
            report=s['volume'].carve(s['obs'],fuse=True)
            # A bounded, checked near-pregrasp translation supplies actual
            # parallax before switching vision off. Return through the same
            # legal bridge; no endpoint/model comes from the evaluator.
            home=s['last'].copy()
            for sign in (1,-1,0):
                target=home.copy();target[s['robot'].base_indices[0]]+=sign*.003
                nodes=api['smooth_segment'](s['last'].copy(),target,24,'observe_near_parallax')
                audit=api['_s12_path_gate'](s['robot'],s['checker'],s['last'],nodes,object_check=True)
                if not audit['passed']:
                    api['s5_note'](s['ctx'],'two_stage_view_refused',dict(step=s['obs']['step'],audit=audit));continue
                for node,n,_ in nodes:api['s5_step'](s,node,n,'observe_near_parallax',object_check=True)
                updated=api['s5_stationary_rgb'](s,'observe_near_settle',max_wait_steps=24)
                report=updated or report
            # Never bridge a declined return by an unchecked final descent.
            if np.max(abs(s['last']-home))>1e-7:
                api['s99_refuse_candidate'](s,'active_view_return_refused');continue
            api['s5_note'](s['ctx'],'two_stage_final_rgb',dict(step=s['obs']['step'],
                exposure_step=s['obs']['image_state']['step'],map=report,
                local_rgb_evidence=getattr(s['volume'],'local_rgb_report',None)))
            s['refined']=True
            return True
    api['s13_log'](s,'stopped',reason='two_stage_original_search_budget');return False


def run(api, ctx):
    s=api['s5_init'](ctx);s['actual_grasps']=0;s['next_branch']='initial'
    if not api['s5_observe_initial'](s):
        api['s13_log'](s,'stopped',reason='initial_rgb_observation_unavailable');return
    while s['actual_grasps']<api['S5_ATTEMPTS']:
        if not prepare(api,s):return
        controller=BlindGrasp(api,s)
        reason=controller.close()
        if reason is None:reason=controller.lift()
        controller.finish(reason or 'completed_blind_lift_and_hold_unverified')
        if reason is None:return # independent evaluator alone decides success
        if s['actual_grasps']>=api['S5_ATTEMPTS'] or not controller.release():return
        raw=s['ctx'].raw;raw.set_visual_input(True)
        np.load=controller.numpy_load
        s['ctx']=controller.visual_ctx
        s['ctx'].inbox.latest=None
        s['obs']=s['ctx'].observe()
        # Full release invalidates all image votes and candidate targets.
        s['volume']=api['_S3_VOLUME'](s['robot'],s['ctx'].robot_description['fingereye_calibration'],s['info'])
        for key in ('candidate_ready','refined','closure_reference','approach_blocked','initial_observation_complete'):
            s.pop(key,None)
        s['candidate_pool']=[];s['contact_search_progress']={};s['search_rounds']=0
        s.setdefault('tried_contacts',[]).append(dict(points=controller.c['points'].tolist(),
            fingers=list(s['robot'].finger_names),regions=list(s['robot'].contact_region_indices),
            local=s['robot'].contact_points.tolist()))
        s['next_branch']='blind_full_release_new_rgb'
        s['attempt']=s['actual_grasps']+1
        api['STAGE3_RELEASE_TICKET']=dict(ready=True,source_attempt=s['actual_grasps'])
        if not api['s5_observe_initial'](s):return
