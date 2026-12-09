"""Broader nearby observed facets for a pair whose two footprints are edge slivers.

This creates alternatives, never changes endpoint/path limits or certifies contact.
"""
import copy
import time
import numpy as np
from scipy.spatial import ConvexHull


def supported_pair_alternatives(m,s,robot,info,initial,candidates,rejected,retime):
    if not candidates:return candidates
    old=next((c for c in candidates if len(c['points'])==2),None)
    if old is None or m._s12_pair_sufficient(old['meta']):return candidates
    saved=old['meta'];real=saved.get('realized_contact_geometry',{})
    radii=np.asarray(real.get('support_radius_m',[]))
    if radii.shape!=(2,):return candidates
    robot.select_pair(saved['contact_fingers'],saved['hand_contact_regions']);m.apply_contact_geometry(robot,saved)
    caps=np.array([p['support_radius_m']for p in robot.selected_patches])
    # Only spend this small slice if both footprints could improve substantially.
    # Fourfold footprint growth is a scheduling preference, not an admission gate.
    if not np.all(caps>4.*np.maximum(radii,1e-7)):return candidates
    cloud=np.asarray(info['collision_points']);hull=ConvexHull(cloud);vertices=cloud[hull.vertices]
    normals=np.array(real['object_normals']);options=[[],[]]
    for plane in np.unique(np.round(hull.equations,9),axis=0):
        face=vertices[abs(vertices@plane[:3]+plane[3])<3e-7]
        if len(face)<3:continue
        origin=face.mean(0);_,_,basis=np.linalg.svd(face-origin,full_matrices=False);basis=basis[:2]
        polygon=ConvexHull((face-origin)@basis.T)
        radius=float(-polygon.equations[:,2].max())
        for k in range(2):
            # Neighbouring normals within twice the declared RGB normal noise.
            sigma=max(float(r.get('normal_uncertainty_rad',.15))for r in saved.get('contact_regions',[])or[{}])
            if plane[:3]@normals[k]<np.cos(2.*sigma):continue
            if min(radius,caps[k])<=4.*max(radii[k],1e-7):continue
            options[k].append((radius,origin+plane[:3]*.0003,plane[:3]))
    if not all(options):return candidates
    combinations=sorted(((a,b)for a in options[0]for b in options[1]),key=lambda p:-min(p[0][0]/caps[0],p[1][0]/caps[1]))
    deadline=time.process_time()+28.;audits=[]
    for a,b in combinations[:2]:
        if time.process_time()>=deadline:break
        goals=np.array([a[1],b[1]]);inward=-np.array([a[2],b[2]])
        robot.ik_surface_info=None;robot.ik_contact_info=info;robot.ik_checker=s['checker']
        robot.ik_seed_hints=[np.asarray(old['q'])];robot.defer_finite_contact=False
        try:
            q,meta=m.optimize(robot,initial,goals,inward)
            # Reuse the just-computed near solution on this exact finite face.
            # No new target or relaxed gate is introduced by the restart.
            if max(meta['per_finger_error_m'])>=.0008:
                first=dict(per_finger_error_m=meta['per_finger_error_m'],normal_error_rad=meta['normal_error_rad'])
                robot.ik_seed_hints=[q]
                q,meta=m.optimize(robot,initial,goals,inward)
                meta['same_surface_restart']=first
        finally:robot.ik_seed_hints=None
        for key in ('contact_fingers','hand_contact_regions','hand_contact_points_local_m','hand_contact_cells_local_m','contact_regions'):
            if key in saved:meta[key]=copy.deepcopy(saved[key])
        meta.update(candidate_id=str(saved['candidate_id'])+'-broad-'+str(len(audits)),
            contact_target_method='nearby_broader_finite_RGB_facets',replaces_object_targets=True,
            previous_targets_m=saved['targets'],proposed_targets_m=goals.tolist())
        passed=m._s12_endpoint_gate(robot,q,meta,s['checker'],initial)
        candidate=m._s12_complete_candidate(robot,s['checker'],initial,q,inward,meta,retime)if passed else None
        if candidate is not None:
            score,terms=m.s11_contact_quality(robot,candidate,initial)
            meta.update(quality_score=score,quality_terms=terms,task_quality=m.s12_task_quality(robot,candidate,info))
            candidates.append(candidate)
            if hasattr(m,'_remember_verified_candidate'):m._remember_verified_candidate(robot,candidate)
        else:rejected.append(meta)
        audits.append(dict(candidate_id=meta['candidate_id'],complete=candidate is not None,
            previous_targets_m=saved['targets'],new_targets_m=goals.tolist(),
            per_finger_error_m=meta['per_finger_error_m'],normal_error_rad=meta['normal_error_rad'],
            first_rejection=meta.get('first_rejection')))
    m.s5_note(s['ctx'],'broader_surface_comparison',dict(audits=audits,pair_retained=True))
    robot.select_pair(saved['contact_fingers'],saved['hand_contact_regions']);m.apply_contact_geometry(robot,saved)
    return candidates


def opposed_source_regions(robot, q):
    """Rank single-region changes by intrinsic opposition at the accepted pose.

    Equal opposite surface forces cancel without relying on table reaction.
    This geometric preference is not a friction, force or contact certificate.
    """
    points,normals,_,_=robot.tips(q);poses=robot.fk(q)
    if len(points)!=2:return []
    rows=[];base=tuple(robot.contact_region_indices)
    for finger,options in enumerate(robot.patch_options):
        transform=poses[robot.contact_links[finger]]
        for region,patch in enumerate(options):
            if region==base[finger]:continue
            radius=float(patch.get('radius_m',robot.selected_patches[finger]['support_radius_m']))
            if radius+1e-12<robot.selected_patches[finger]['support_radius_m']:continue
            normal=transform[:3,:3]@patch['normal']
            point=transform[:3,:3]@patch['point']+transform[:3,3]
            angle=float(np.arccos(np.clip(-normal@normals[1-finger],-1.,1.)))
            regions=list(base);regions[finger]=region
            rows.append(dict(regions=regions,finger=finger,opposition_error_rad=angle,
                radius_m=radius,displacement_m=float(np.linalg.norm(point-points[finger]))))
    return sorted(rows,key=lambda row:(round(row['opposition_error_rad'],6),
        -row['radius_m'],row['displacement_m']))


def prefer_source_alternatives(candidates):
    """Compare a checked source alternative only with its own retained parent.

    Original task ranking between unrelated candidates remains in force.
    Recompute the normal comparison from realized FK after any RGB repair.
    A robust load or closure-coverage loss never earns this preference.
    """
    ordered=list(candidates)
    for child in list(candidates):
        meta=child['meta'];relation=meta.get('source_surface_alternative')
        if not relation:continue
        parent=next((c for c in ordered if c['meta'].get('candidate_id')==relation['parent_candidate_id']),None)
        if parent is None:continue
        if not meta.get('feasibility_passed') or not meta.get('closure_coverage',{}).get('all_budgeted',False):continue
        before=parent['meta'];old=before.get('task_quality',{}).get('robust',{});new=meta.get('task_quality',{}).get('robust',{})
        if old.get('gravity_feasible',False) and not new.get('gravity_feasible',False):continue
        if any(float(new.get(k,0.))+1e-12<float(old.get(k,0.)) for k in
               ('minimum_task_margin','lateral_margin','torque_margin')):continue
        errors=[]
        for c in (parent,child):
            normals=np.asarray(c['meta'].get('realized_contact_geometry',{}).get('hand_normals',[]))
            inward=np.asarray(c['inward'])
            if normals.shape!=inward.shape:break
            errors.append(np.arccos(np.clip(np.sum(normals*inward,axis=1),-1.,1.)))
        if len(errors)!=2:continue
        sigma=np.array([x.get('normal_uncertainty_rad',.15)for x in before.get('contact_regions',[])])
        if sigma.shape!=errors[0].shape:continue
        if not np.all(errors[1]<=errors[0]+1e-9) or not np.any(errors[0]-errors[1]>sigma):continue
        child_index=next(i for i,c in enumerate(ordered)if c is child)
        parent_index=next(i for i,c in enumerate(ordered)if c is parent)
        if child_index>parent_index:
            ordered.pop(child_index);ordered.insert(parent_index,child)
            meta['source_surface_preference']=dict(parent_candidate_id=before['candidate_id'],
                original_error_rad=errors[0].tolist(),new_error_rad=errors[1].tolist(),
                normal_uncertainty_rad=sigma.tolist(),nominal_model_preserved=True,
                source='same-target surface alignment preference, not a load certificate')
    return ordered


def opposed_source_alternative(m,s,robot,info,initial,candidates,rejected,retime,*,allocation=None):
    """Joint and single source-surface alternatives within the original comparison slice."""
    old=candidates[0];saved=old['meta']
    if len(old['points'])!=2 or not saved.get('closure_coverage',{}).get('all_budgeted',False):return candidates
    robot.select_pair(saved['contact_fingers'],saved['hand_contact_regions']);m.apply_contact_geometry(robot,saved)
    q0=np.asarray(old['q']);_,normals,_,_=robot.tips(q0)
    mismatch=float(np.arccos(np.clip(-normals[0]@normals[1],-1.,1.)))
    noise=sum(float(x.get('normal_uncertainty_rad',.15))for x in saved.get('contact_regions',[]))
    if not noise or mismatch<=noise:return candidates
    proposals=[row for row in opposed_source_regions(robot,q0)if row['opposition_error_rad']+noise<mismatch]
    guard=getattr(robot,'_planning_comparison',None)or{}
    remaining=28. if allocation is None else max(0.,28.-allocation['spent'])
    if allocation is not None and allocation['used']>=2:return candidates
    deadline=min(time.process_time()+remaining,guard.get('deadline_cpu_s',525.),525.)
    if deadline-time.process_time()<4.:return candidates
    attributes=('ik_seed_hints','ik_deadline_ceiling','ik_surface_info','ik_contact_info','defer_finite_contact')
    missing=object();previous={k:getattr(robot,k,missing)for k in attributes};local=robot.contact_points.copy()
    audits=[];started=time.process_time()
    try:
        if s['checker'] is not None and len(getattr(robot,'base_indices',()))>=6:
            from kinematic_candidates import local_joint_region_proposals
            caps=[p['support_radius_m']for p in robot.selected_patches]
            paired=local_joint_region_proposals(robot,q0,np.asarray(saved['targets']),
                np.asarray(old['inward']),s['checker'],caps,saved['hand_contact_regions'],
                limit=8,iterations=80,deadline=min(deadline,time.process_time()+max(0.,deadline-time.process_time())/4.))
            joint=[];deferred_joint=[]
            for candidate in paired:
                changed=[i for i,(a,b)in enumerate(zip(candidate['regions'],saved['hand_contact_regions']))if a!=b]
                if len(changed)!=2:continue
                near=(max(candidate['position_error_m'])<.0008 and candidate['table_clearance_m']>=.00065
                    and s['checker'].check(np.asarray(candidate['q']))['passed'])
                (joint if near else deferred_joint).append(dict(regions=list(candidate['regions']),changed_fingers=changed,
                    q_seed=np.asarray(candidate['q']).tolist(),
                    ranking_pairs_examined=candidate.get('pairs_examined'),
                    ranking_iterations=candidate.get('completed_iterations'),
                    ranking_cpu_s=candidate.get('ranking_cpu_s'),
                    score=float(candidate['score']),normal_error_rad=candidate['normal_error_rad'],
                    table_clearance_m=float(candidate['table_clearance_m']),
                    source='joint URDF working surfaces and complete-hand geometry; preserved support discs'))
            proposals=joint+proposals+deferred_joint
        for row in proposals[:2 if allocation is None else 1]:
            if time.process_time()>=deadline:break
            if allocation is not None:allocation['used']+=1
            robot.select_pair(saved['contact_fingers'],row['regions'])
            binding=dict(contact_fingers=list(saved['contact_fingers']),hand_contact_regions=list(row['regions']),
                hand_contact_points_local_m=local.tolist(),
                hand_contact_cells_local_m=copy.deepcopy(saved.get('hand_contact_cells_local_m',[[p.tolist()]for p in local])))
            for k,(before,after)in enumerate(zip(saved['hand_contact_regions'],row['regions'])):
                if before==after:continue
                binding['hand_contact_points_local_m'][k]=robot.contact_points[k].tolist()
                binding['hand_contact_cells_local_m'][k]=[robot.contact_points[k].tolist()]
            m.apply_contact_geometry(robot,binding)
            robot.ik_surface_info=None;robot.ik_contact_info=None
            robot.ik_seed_hints=[np.asarray(row.get('q_seed',q0),float)];robot.defer_finite_contact=True
            ceiling=previous['ik_deadline_ceiling']
            robot.ik_deadline_ceiling=min(deadline,float('inf')if ceiling is missing or ceiling is None else ceiling)
            inward=np.asarray(old['inward']);q,meta=m.optimize(robot,q0,np.asarray(saved['targets']),inward)
            for key in ('contact_regions','height_fraction','geometry_source','contact_fingers','contact_count','contact_target_method','approach_retreat_m','target_interval'):
                if key in saved:meta[key]=copy.deepcopy(saved[key])
            meta.update(binding,hand_contact_regions=row['regions'],candidate_id=str(saved['candidate_id'])+'-source-'+str(len(audits)))
            passed=m._s12_endpoint_gate(robot,q,meta,s['checker'],initial)
            # A retained interval target already includes its outward offset.
            # Preserve it exactly instead of stacking another retreat.
            if not passed and not saved.get('target_interval'):
                q,meta,passed=m._s12_retry_target_interval(robot,q0,q,meta,info,s['checker'],initial,deadline)
            meta.update(binding,source_surface_alternative=dict(parent_candidate_id=saved['candidate_id'],
                proposal=row,original_opposition_error_rad=mismatch,normal_noise_rad=noise,
                inherited_deadline_cpu_s=deadline))
            candidate=m._s12_complete_candidate(robot,s['checker'],initial,q,inward,meta,retime)if passed else None
            if candidate is not None:
                score,terms=m.s11_contact_quality(robot,candidate,initial)
                meta.update(quality_score=score,quality_terms=terms,selected_patches=copy.deepcopy(robot.selected_patches),
                    task_quality=m.s12_task_quality(robot,candidate,info))
                if not meta.get('closure_coverage',{}).get('all_budgeted',False):
                    meta['first_rejection']='source_alternative_actual_closure_coverage';candidate=None
                elif m.s99_candidate_key(candidate) in s.get('rejected_candidate_keys',set()):candidate=None
            audits.append(dict(regions=row['regions'],complete=candidate is not None,
                normal_error_rad=meta.get('normal_error_rad'),first_rejection=meta.get('first_rejection')))
            if candidate is None:rejected.append(meta);continue
            candidates.append(candidate);m._remember_verified_candidate(robot,candidate)
            break
    finally:
        if allocation is not None:allocation['spent']+=time.process_time()-started
        for key,value in previous.items():
            if value is missing:
                if hasattr(robot,key):delattr(robot,key)
            else:setattr(robot,key,value)
        robot.select_pair(saved['contact_fingers'],saved['hand_contact_regions']);m.apply_contact_geometry(robot,saved)
        m.s5_note(s['ctx'],'source_surface_comparison',dict(proposals=len(proposals),audits=audits,
            original_candidate_retained=True,cpu_s=time.process_time()-started,deadline_cpu_s=deadline,
            source_allocation=copy.deepcopy(allocation),
            source='joint and single URDF source surfaces; original shared deadline and full gates'))
    return candidates
