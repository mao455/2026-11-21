"""Review recorded physics; never change the controller or success verdict."""
from pathlib import Path
from collections import deque, Counter
import json, time, argparse
ROOT = Path(__file__).resolve().parent

def review():
    collection = json.loads((ROOT / 'state.json').read_text())
    reviewed = []
    for attempt in collection['attempts']:
        row = {k: attempt[k] for k in ('hand', 'object_id', 'success', 'video', 'duration_s', 'video_check', 'error') if k in attempt}
        session = Path(attempt['session'])
        ep = session / 'episode'
        if not row['success']:
            row['failure'] = attempt.get('physics', {}).get('failure', row.get('error'))
            reviewed.append(row)
            continue
        hand = json.loads((session / 'hand_model/description.json').read_text())
        ownership = {link: chain['finger'] for chain in hand['finger_chains'] for link in chain['links']}
        with (ep / 'steps.jsonl').open() as stream:
            hold = [json.loads(line) for line in deque(stream, maxlen=240)]
        histogram, finger_frames = Counter(), Counter()
        longest = run = 0
        for step in hold:
            forces = Counter()
            for link, contact in step['contacts'].items():
                if link in ownership:
                    forces[ownership[link]] += max(0., contact['normal_force_sum_n'])
            active = {finger for finger, force in forces.items() if force >= .001}
            histogram[len(active)] += 1
            finger_frames.update(active)
            run = run + 1 if len(active) >= 3 else 0
            longest = max(longest, run)
        fraction = sum(n for count, n in histogram.items() if count >= 3) / max(1, len(hold))
        row['three_finger_evidence'] = dict(
            source=str(ep / 'steps.jsonl'), mode_requested=hand.get('contact_mode'),
            threshold_per_finger_n=.001, hold_samples=len(hold), hold_s=len(hold)/120,
            simultaneous_finger_count_histogram=dict(histogram),
            fraction_with_at_least_three=fraction,
            longest_continuous_three_finger_s=longest/120,
            finger_contact_frames=dict(finger_frames),
            verified_three_finger_hold=(len(hold) == 240 and fraction == 1.0))
        row['hold_min_lift_mm'] = 1000 * attempt['physics']['hold_min_lift_m']
        row['hold_clearance_mm'] = 1000 * attempt['physics']['hold_min_table_clearance_m']
        reviewed.append(row)
    selections = {}
    priority = collection['priority_objects']
    for hand in ('wuji', 'threefinger'):
        candidates = [row for row in reviewed if row['hand'] == hand and row['success']]
        candidates.sort(key=lambda row: (-row['three_finger_evidence']['fraction_with_at_least_three'], row['object_id'] not in priority, priority.index(row['object_id']) if row['object_id'] in priority else 99))
        selections[hand] = candidates[:2]
    result = dict(collection_status=collection['status'], active=collection['active'],
                  preference='Three physically contacting fingers during successful lifted hold, for either hand',
                  counts=collection['counts'], selected=selections, attempts=reviewed,
                  updated_unix=time.time())
    temporary = ROOT / 'selection.tmp.json'
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(ROOT / 'selection.json')
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    previous = None
    while True:
        result = review()
        signature = json.dumps({k: result[k] for k in ('collection_status', 'active', 'counts', 'attempts')}, sort_keys=True)
        if signature != previous:
            print(json.dumps({k: result[k] for k in ('collection_status', 'active', 'counts')}, ensure_ascii=False), flush=True)
            for row in result['attempts']:
                print(row['hand'], row['object_id'], row['success'], row.get('three_finger_evidence', {}).get('fraction_with_at_least_three'), row.get('failure'), flush=True)
            previous = signature
        if not args.watch or result['collection_status'] != 'running':
            break
        time.sleep(10)
