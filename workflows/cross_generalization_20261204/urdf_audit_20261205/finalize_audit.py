from pathlib import Path
import json, hashlib, collections

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
FINAL_CASES = ['v17_xhand_56856', 'v17_threefinger_cylinder', 'v17_wuji_56856_retry', 'v17_wuji_15836']
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
final_source = ROOT / 'source_v17'
modules = {p.name: sha(p) for p in final_source.glob('*.py')}
report = dict(
    scope='Fixed original scenes; four explicitly named final v17 runs. Earlier versions retained separately, never pooled into a success rate.',
    source=str(SOURCE), final_frozen_source=str(final_source), final_expected_cases=FINAL_CASES,
    final_frozen_module_hashes=modules,
    live_module_mismatches=[n for n,h in modules.items() if not (SOURCE/n).exists() or sha(SOURCE/n)!=h],
    trials={}, cpu_tests=dict(total=72,passed=71,skipped=1,log=str(ROOT/'cpu_final.log')),
    evaluator_changes=False, actuator_changes=False, object_asset_changes=False,
    final_lift_change='The existing once-only bounded +2 mm verification now also executes on stop_supported, as well as stop_unknown. This changes commanded displacement in supported cases, not scoring thresholds; it is not evidence of improved contact force or slip resistance.',
    final_changes_after_v14=[
        'Settled resistance additionally requires meaningful absolute pad tracking error.',
        'A fresh tracked observation renews only the next bounded probe; a transient velocity excursion is not a permanent stop.',
        'Probe rounds derive from physical travel and URDF patch resolution, capped by remaining episode steps with proof/recovery reserve.',
        'The final verification displacement no longer depends on supported versus unresolved RGB status.',
        'Worst-clearance diagnostic matches the deployed objective; unused exploratory normal feasibility solver removed.'
    ],
    sensor_contract='Policy uses public RGB, own URDF geometry and measured encoders. Native object/contact data are offline diagnosis and independent scoring only.',
    limitations=[
        'Individual fixed-scene trials are not an estimate of general grasp success rate.',
        'No claim that arbitrary URDF alone supplies camera calibration, friction, compliance or drive dynamics.',
        'Existing two/three-contact search and 45-degree palm cone do not cover every hand/object feasible grasp.',
        'Separate preload recovery remains disabled; only bounded probing/preload within closure is deployed.',
        'Only FK and new task-space feedback invariance were checked; whole policy still expects the runner floating-base coordinate contract.'
    ])
for ep in sorted(ROOT.glob('v1[4567]_*/episode')):
    result_path = ep/'result.json'
    if not result_path.exists():
        continue
    result=json.loads(result_path.read_text())
    phases=collections.Counter(); notes=collections.Counter(); frames=0
    stops=[]; decisions=[]; verifications=[]; budgets=[]
    for line in ((ep/'agent_trace.jsonl').open() if (ep/'agent_trace.jsonl').exists() else []):
        r=json.loads(line)
        if r.get('op')=='step':
            frames+=r['steps']; phases[r['phase']]+=r['steps']
        if r.get('op')!='note':
            continue
        n=json.loads(r['text']); notes.update(n.keys())
        for key in ['s5_closure_kinematic_stop','s5_closure_geometry_stop','s5_probe_budget_complete']:
            if key in n: stops.append({key:n[key]})
        for key in ['s5_proof_decision','s5_middle_decision','s5_final_decision']:
            if key in n: decisions.append({key:n[key]})
        if 's5_closure_round_budget' in n: budgets.append(n['s5_closure_round_budget'])
        if 'final_lift_verification' in r['text'] or 'unknown_final_excitation' in r['text']:
            verifications.append(n)
    version=ep.parent.name.split('_')[0]
    strategy=ROOT/('source_'+version)/'strategy.py'
    report['trials'][ep.parent.name]=dict(
        outcome_class=('infrastructure_timeout_no_physics' if not result.get('requested_control_steps') and result.get('error') else 'physical_success' if result.get('success') else 'physical_failure'),
        final_source_trial=ep.parent.name in FINAL_CASES,
        result=result, physics_steps_in_trace=frames,
        scored_steps=(result.get('physics') or {}).get('steps'),
        all_requested_steps_scored=frames==(result.get('physics') or {}).get('steps')==result.get('requested_control_steps'),
        controller_hash_matches_frozen_strategy=result.get('controller_sha256')==sha(strategy),
        phase_steps=dict(phases),events=dict(notes),stops=stops,decisions=decisions,
        closure_budgets=budgets,final_lift_verifications=verifications)
report['final_pending_cases']=[n for n in FINAL_CASES if n not in report['trials']]
report['final_complete']=not report['final_pending_cases']
report['evidence_files']={n:str(ROOT/n) for n in ['closure_before.json','reserve_replay.json','feedback_replay.json','fk_invariance.json','xhand_lift_trace.json','wuji15836_contact_audit.json']}
(ROOT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
for label,row in report['trials'].items():
    r=row['result'];p=r.get('physics') or {}
    print(label,'success',r.get('success'),'error',r.get('error'),'geometry',p.get('geometry_passed'),'lift_mm',1000*p.get('hold_min_lift_m',0),'all_steps_scored',row['all_requested_steps_scored'],'hash_match',row['controller_hash_matches_frozen_strategy'])
print('pending',report['final_pending_cases'],'live_mismatches',report['live_module_mismatches'])
