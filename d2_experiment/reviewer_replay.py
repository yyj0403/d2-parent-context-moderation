"""CPU controls for D2 from the published score archive and frozen parent arms."""
import argparse
import csv
import hashlib
import json
import re
import tarfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from analyze import Paired, predict, train_parameters
from diagnostics import matched_threshold
from direction_analysis import action_rates, thresholds
from run import REFERENCE, normalized

MODELS = ("qwen", "ministral", "olmo", "gemma4")
REPS = 5000
SEED = 20261125
STAGE_HASHES = {
    "dev": "7b560e3d586f4c23ef41040e0481112fac4cb5b6da53792ff6ec26a8be18908b",
    "cad": "e2041451eacafc1003672047689810bd7fb092db8f95a03a5d86a4d32cea58ea",
}


def load_jsonl(stream):
    return [json.loads(line) for line in stream if line.strip()]


def load_stage(data_dir, stage, arrays):
    p = data_dir / f"{stage}.jsonl"
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == STAGE_HASHES[stage]
    rows = load_jsonl(raw.splitlines())
    for field, key in (("idx","rank"),("group","group")):
        ranks = np.unique([row[field] for row in rows], return_inverse=True)[1]
        assert np.array_equal(ranks, arrays[f"{stage}_{key}"])
    assert np.array_equal([row["label"] for row in rows], arrays[f"{stage}_label"])
    assert np.array_equal([bool(REFERENCE.search(row["target"])) for row in rows], arrays[f"{stage}_cue"])
    return rows


def paired(arrays, model, stage):
    m0 = arrays[f"{model}_{stage}_C0_margin"]
    m1 = arrays[f"{model}_{stage}_C1_margin"]
    return Paired(arrays[f"{stage}_rank"], arrays[f"{stage}_group"], arrays[f"{stage}_label"],
                  m0 > 0, m1 > 0, m0, m1, arrays[f"{stage}_cue"], np.zeros_like(m0),
                  np.zeros(len(m0), bool), arrays[f"{model}_{stage}_C1_truncated"])


@lru_cache(maxsize=3)
def group_weights(count):
    rng = np.random.default_rng(SEED)
    return rng.multinomial(count, np.full(count, 1 / count), size=REPS).astype(np.float64)


def metrics(groups, columns):
    _, idx = np.unique(groups, return_inverse=True)
    size = np.bincount(idx)
    sums = np.column_stack([np.bincount(idx, weights=values) for values in columns])
    weights = group_weights(len(size))
    return sums.sum(axis=0), weights @ sums, weights @ size


def interval(a):
    return [float(v) for v in np.quantile(a, [.025, .975])]


def effect(base, new, labels, groups):
    positive = labels == 0
    release_difference = base.astype(int) - new
    fp = np.where(positive, 0, release_difference)
    fn = np.where(positive, release_difference, 0)
    point, boot, n = metrics(groups, [fp, fn])
    out = {"fp_removed": int(point[0]), "fn_added": int(point[1])}
    for k in (1, 2, 3, 5):
        out[f"k{k}"] = {"per100": float(100*(point[0]-k*point[1])/len(labels)),
                         "ci95": interval(100*(boot[:,0]-k*boot[:,1])/n)}
    den_ci = interval(boot[:,1])
    out["break_even"] = {
        "point": float(point[0]/point[1]) if point[1] > 0 else None,
        "ci95": interval(boot[:,0]/boot[:,1]) if np.all(boot[:,1] > 0) else None,
        "denominator_ci95": den_ci,
        "positive_denominator_fraction": float(np.mean(boot[:,1] > 0)),
    }
    return out


def pick_by_share(order, before, calls, h_calls):
    h = order[before[order]]
    n = order[~before[order]]
    h_calls = min(max(h_calls, calls-len(n)), len(h))
    return np.concatenate((h[:h_calls], n[:calls-h_calls]))


def routing(data, folds, budget, aligned):
    chosen = {k:np.zeros(len(data.ids),bool) for k in ("margin","flip","action","h0","h25","h50","h75","h100")}
    final = data.after.copy()
    fixed_cuts = np.zeros(len(data.ids))
    fold_notes = []
    cumulative_calls = 0
    for fold in np.unique(folds):
        mask = folds == fold
        order_in_pool = np.flatnonzero(mask)
        train, test = data.subset(~mask), data.subset(mask)
        assert not (set(train.groups) & set(test.groups))
        cut = matched_threshold(train) if aligned else 0.
        train, test = thresholds(train, after=cut), thresholds(test, after=cut)
        final[mask] = test.after
        fixed_cuts[mask] = cut
        calls = int(budget*len(test.ids)) // 100
        params = train_parameters(train)
        if params is None:
            raise ValueError("Both repair and regression events are needed in each training fold")
        _, _, model_scores = predict(test, params, np.quantile(np.abs(train.margin), (.25, .5, .75)))
        flip = model_scores["flip"]
        rates = action_rates(train)
        fallback = float((train.gain[train.flip]==1).mean())
        direction = [rates[arm]["rate"] if rates[arm]["rate"] is not None else fallback for arm in ("N","H")]
        ranking = {"margin": -np.abs(test.margin), "flip": flip,
                   "action": flip*(2*np.asarray(direction)[test.before.astype(int)]-1)}
        order = {k:np.lexsort((test.ids,-v)) for k,v in ranking.items()}
        ids = {k:v[:calls] for k,v in order.items()}
        for share in (0,25,50,75,100):
            h_calls = ((cumulative_calls+calls)*share+50)//100 - (cumulative_calls*share+50)//100
            ids[f"h{share}"] = pick_by_share(order["flip"],test.before,calls,h_calls)
        cumulative_calls += calls
        for key, values in ids.items():
            assert len(values)==calls and len(np.unique(values))==calls
            chosen[key][order_in_pool[values]]=True
        fold_notes.append({"fold":int(fold),"calls":calls,"blocked":int(test.before.sum()),"cut":float(cut)})
    return chosen, final, fixed_cuts, fold_notes


def replay(data, folds, budget, aligned=True):
    chosen, revised, _, fold_info = routing(data,folds,budget,aligned)
    actions = {k:np.where(mask,revised,data.before) for k,mask in chosen.items()}
    actions["c0"] = data.before
    count = {}
    for k, selection in chosen.items():
        blocked = int(np.sum(selection & data.before))
        count[k] = {
            "calls":int(selection.sum()),"selected_blocked":blocked,"selected_released":int(selection.sum())-blocked,
            "h_to_n":int(np.sum(selection & data.before & ~revised)),
            "n_to_h":int(np.sum(selection & ~data.before & revised)),
            "fp_neutral_removed":int(np.sum((data.before.astype(int)-actions[k])[data.labels==1])),
        }
    comparisons = {f"{k}_vs_{ref}":effect(actions[ref],actions[k],data.labels,data.groups)
                   for k in ("action","h0","h25","h50","h75","h100") for ref in ("c0","margin")}
    comparisons["h50_vs_action"] = effect(actions["action"],actions["h50"],data.labels,data.groups)
    comparisons["action_vs_flip"] = effect(actions["flip"],actions["action"],data.labels,data.groups)
    return {"n":len(data.ids),"c0_blocked":int(data.before.sum()),
            "c0_precision":float(np.mean(data.labels[data.before]==0)),
            "folds":fold_info,"policies":count,"effects":comparisons}


def matched(data, rows, folds, records):
    by_id = {row["id"]:row["arms"] for row in records}
    keep = np.array([row["idx"] in by_id for row in rows])
    indices = [row["idx"] for row, use in zip(rows,keep) if use]
    original = data.subset(keep)
    margins = {k:np.array([by_id[idx][k]["d"] for idx in indices]) for k in ("C0","C1","C2")}
    assert len(indices)==len(by_id)==len(records)==12246
    same_batch = replace(original, after=margins["C1"]>0, margin_after=margins["C1"])
    out = {}
    for aligned in (False,True):
        chosen, c1, cuts, fold_info = routing(same_batch, folds[keep],5,aligned)
        replies = {"c0_rerun":margins["C0"]>0, "real":c1, "wrong":margins["C2"]>cuts}
        out["aligned" if aligned else "raw"] = {"folds":fold_info,"policies":{}}
        current = out["aligned" if aligned else "raw"]["policies"]
        for policy in ("action","h50","margin"):
            mask=chosen[policy]
            final={k:np.where(mask, action, original.before) for k,action in replies.items()}
            current[policy] = {
                "calls":int(mask.sum()),"blocked":int(np.sum(mask & original.before)),
                "rerun_action_changes":int(np.sum(final["c0_rerun"]!=original.before)),
                **{f"{k}_vs_c0":effect(original.before,a,original.labels,original.groups) for k,a in final.items()},
                "real_vs_wrong":effect(final["wrong"],final["real"],original.labels,original.groups)
            }
    return out


def parent_matcher(path):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="a734820a63c87994781d182692e6dc7ec262c402016971a7fa31946ced0d470c"
    terms = {" ".join(row["lemma"].split()).casefold()
             for row in csv.DictReader(raw.decode("utf-8").splitlines(),delimiter="\t")
             if row["level"]=="conservative" and row["category"] in {"cds","ps"} and row["lemma"].strip()}
    assert len(terms)==1082
    patterns = [r"\s+".join(re.escape(word) for word in term.split())
                for term in sorted(terms,key=lambda x:(-len(x),x))]
    return re.compile(r"(?<!\w)(?:"+"|".join(patterns)+r")(?!\w)",re.I)


def parent_strata(data, rows, lex):
    hit = np.array([bool(lex.search(normalized(row["context"]))) for row in rows])
    delta = data.after.astype(int)-data.before
    cells = []
    for label in range(3):
        for lexical in (False,True):
            where = (data.labels==label)&(hit==lexical)
            cells.append({"label":label,"hit":lexical,"n":int(where.sum()),"net_blocks":int(delta[where].sum()),
                          "c0":int(data.before[where].sum()),"c1":int(data.after[where].sum())})
    return {"cells":cells,"hit_rate":float(hit.mean()),"change_pp":float(100*delta.mean())},hit


def decompose(gold, cad, factors):
    def arrays(strata):
        cells = strata["cells"]
        n = np.array([r["n"] for r in cells]).reshape(3,2)
        d = np.array([r["net_blocks"] for r in cells]).reshape(3,2)
        if factors=="reference_label": n,d=n.sum(1),d.sum(1)
        if factors=="parent_lexicon": n,d=n.sum(0),d.sum(0)
        return n/n.sum(), d/n
    g,r=arrays(gold)
    c,s=arrays(cad)
    return {"composition_pp":float(100*np.sum((c-g)*(s+r)/2)),
            "within_strata_pp":float(100*np.sum((c+g)*(s-r)/2)),
            "cad_at_gold_mix_pp":float(100*np.sum(g*s))}


def cad_parent_labels(path, rows, data):
    with ZipFile(path) as archive, archive.open("utterances.jsonl") as f:
        label_by_id = {r["id"]:r["meta"].get("annotation_Primary") for r in load_jsonl(f)}
    values = [label_by_id[r["parent_id"]] for r in rows]
    delta = data.after.astype(int)-data.before
    return {label or "(missing)": {"n":values.count(label),
            "net_blocks":int(delta[np.array([v==label for v in values])].sum())}
            for label in sorted(set(values),key=str)}


def from_tar(path, member):
    with tarfile.open(path,"r:gz") as archive, archive.extractfile(member) as f:
        return load_jsonl(f)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("d2_experiment/results"))
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    with np.load(args.scores,allow_pickle=False) as source, threadpool_limits(limits=1):
        datasets={s:load_stage(args.data,s,source) for s in ("dev","cad")}
        out={"bootstrap_reps":REPS,"budget":{},"matched":{},"parent_shift":{}}
        for model in MODELS:
            out["budget"][model]={}
            for stage in datasets:
                x=paired(source,model,stage)
                out["budget"][model][stage]={str(b):replay(x,source[f"{stage}_fold"],b) for b in (5,25)}
            print(f"Replayed {model}",flush=True)
        archives={"qwen":("extension_raw_scores.tar.gz","results/mechanism/cad_scores.jsonl"),
                  "ministral":("fourth_round_raw_scores.tar.gz","results/ministral_parent_replication/cad_scores.jsonl")}
        manifest=from_tar(args.results/"extension_raw_scores.tar.gz","data/mechanism/cad_manifest.jsonl")
        for model, (name, member) in archives.items():
            records=from_tar(args.results/name,member)
            assert {r["id"] for r in records}=={r["id"] for r in manifest}
            out["matched"][model]=matched(paired(source,model,"cad"),datasets["cad"],source["cad_fold"],records)
        lex=parent_matcher(args.data/"hurtlex_EN_1.2.tsv")
        for model in MODELS:
            stats = {}
            for stage, rows in datasets.items():
                x=paired(source,model,stage)
                stats[stage], hit=parent_strata(x, rows, lex)
                if stage=="cad":
                    checked={row["idx"]:flag for row,flag in zip(rows,hit)}
                    assert all(checked[r["id"]]==(r["lexicon_hits"]>0) for r in manifest)
            stats["decomposition"]={k:decompose(stats["dev"],stats["cad"],k)
                                      for k in ("reference_label","parent_lexicon","joint")}
            out["parent_shift"][model]=stats
        out["parent_shift"]["qwen"]["cad"]["parent_labels"]=cad_parent_labels(args.data/"contextual-abuse.zip",
                                                                               datasets["cad"],paired(source,"qwen","cad"))
        out["precision"]={}
        for b in (5,25):
            items=[v[s][str(b)] for v in out["budget"].values() for s in datasets]
            out["precision"][str(b)]={ref:float(spearmanr([v["c0_precision"] for v in items],
                [v["effects"][f"action_vs_{ref}"]["k1"]["per100"] for v in items]).statistic) for ref in ("c0","margin")}
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
