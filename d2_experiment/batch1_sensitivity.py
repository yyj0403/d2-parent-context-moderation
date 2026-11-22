import argparse
import json
from pathlib import Path

import numpy as np

from analyze import load_paired
from run import DATA, OUTPUT, Scorer, read_rows, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--stage", choices=("dev", "confirm", "cad"), default="dev")
parser.add_argument("--margin-limit", type=float, default=1.0)
args = parser.parse_args()
stage = args.stage
folder=OUTPUT/'qwen'
source = DATA / ("sealed/confirm.jsonl" if stage == "confirm" else f"{stage}.jsonl")
rows=read_rows(source)
data=load_paired(folder,stage,'P1',rows)
identity=json.loads((folder/'probe_report.json').read_text())
scorer=Scorer(Path('model/qwen'),'qwen')
assert scorer.model_identity==identity['scorer']
scorer.label_ids=identity['label_ids']
indices=np.flatnonzero(np.minimum(np.abs(data.margin),np.abs(data.margin_after))<=args.margin_limit)
by_id={row['idx']:row for row in rows}
scorer.load_model()
new={}
diffs={}
for condition, old in (('C0',data.before),('C1',data.after)):
    fresh=old.copy()
    max_drift=0
    reference=data.margin if condition=='C0' else data.margin_after
    for i in indices:
        record=scorer.prepare(by_id[data.ids[i]],'P1',condition,True)
        (out,),_=scorer.forward([record])
        fresh[i]=out['action']=='H'
        max_drift=max(max_drift,abs(out['d']-reference[i]))
    new[condition]=fresh
    diffs[condition]={'changed_actions':int((fresh!=old).sum()),'max_margin_drift':max_drift}
gain=(new['C0']!=(data.labels==0)).astype(int)-(new['C1']!=(data.labels==0)).astype(int)
lookup=dict(zip(data.ids,gain))
strategies={}
selection=read_rows(folder/f'{stage}_selection_25.jsonl')
for mode in ('low','net','repair'):
    if mode not in selection[0]['selected']:
        continue
    selected=[row['id'] for row in selection if row['selected'][mode]]
    net=sum(lookup[idx] for idx in selected)
    strategies[mode]=dict(n=len(selected),net=int(net),net_per100=100*net/len(data.ids))
out={'selection_rule':f'min(abs(original C0 margin),abs(original C1 margin)) <= {args.margin_limit}',
     'rerun_pairs':len(indices),'batch':1,'original_pool':len(data.ids),'decisions':diffs,
     'new_repair':int((gain==1).sum()),'new_regression':int((gain==-1).sum()),
     'g_changed':int((gain!=data.gain).sum()),'within_original_fixed_selections':strategies}
filename = "batch1_sensitivity.json" if stage == "dev" else f"{stage}_batch1_sensitivity.json"
write_json(folder/filename,out)
print(json.dumps(out),flush=True)
