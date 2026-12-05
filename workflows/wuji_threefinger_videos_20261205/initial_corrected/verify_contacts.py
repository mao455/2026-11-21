from collections import deque,Counter
import json

def verify(episode,report_path=None):
    hand=json.loads((episode.parent/'hand_model/description.json').read_text())
    owners={link:chain['finger'] for chain in hand['finger_chains'] for link in chain['links']}
    with (episode/'steps.jsonl').open() as stream:tail=deque(stream,maxlen=240)
    hold=[]
    for line in tail:
        row=json.loads(line);forces={}
        for link,contact in row['contacts'].items():
            digit=owners.get(link)
            if digit is not None:forces[digit]=forces.get(digit,0.)+max(0.,float(contact['normal_force_sum_n']))
        hold.append({'step':row['step'],'forces_n':forces,'active_digits':[d for d,f in forces.items() if f>1e-5]})
    histogram=Counter(len(r['active_digits']) for r in hold)
    fraction=sum(len(r['active_digits'])>=3 for r in hold)/max(1,len(hold))
    result={'three_finger_verified':len(hold)==240 and fraction>=.95,'requested_contact_mode':hand.get('contact_mode'),'hold_samples':len(hold),'hold_seconds':len(hold)/120,'three_or_more_fingers_fraction':fraction,'minimum_simultaneous_fingers':min((len(r['active_digits']) for r in hold),default=0),'finger_count_histogram':dict(histogram),'fingers':sorted({d for r in hold for d in r['active_digits']}),'source':'original evaluator native per-body contact forces in steps.jsonl, mapped through URDF finger chains','positive_force_threshold_n':1e-5,'samples':hold}
    if report_path is not None:report_path.write_text(json.dumps(result,indent=2))
    return {k:v for k,v in result.items() if k!='samples'}
