"""Reconstruct CAD pairs from the auditable Cornell ConvoKit release."""

import json
from collections import Counter
from zipfile import ZipFile

from run import DATA, OUTPUT, ShingleIndex, fingerprint, load_data, normalized, write_json, write_rows


SOURCE = "https://zissou.infosci.cornell.edu/convokit/datasets/contextual-abuse/contextual-abuse.zip"
SHA256 = "bfa29bf249b47a15dda37afb940e75e14ed7b7c8dc594988953689e46be29a27"
LABELS = {"IdentityDirectedAbuse": 0, "Neutral": 1, "CounterSpeech": 2}
SPLITS = {"train", "dev", "test"}


def available(text):
    return isinstance(text, str) and normalized(text) not in (
        "", "na", "[deleted]", "[removed]", "[unavailable]",
    )


def main():
    archive_path = DATA / "contextual-abuse.zip"
    digest = fingerprint(archive_path.read_bytes())
    assert digest == SHA256
    with ZipFile(archive_path) as archive, archive.open("utterances.jsonl") as content:
        source = [json.loads(line) for line in content if line.strip()]
    posts = {row["id"]: row for row in source}
    assert len(posts) == len(source) == 26550

    gold, _ = load_data(DATA)
    gold_texts = {normalized(row[field]) for row in gold for field in ("target", "context")}
    gold_index = ShingleIndex(gold_texts)
    flow = Counter()
    kept = []
    for target in source:
        meta = target["meta"]
        category = meta.get("annotation_Primary")
        if meta.get("entry_type") != "comment":
            flow["skip_not_comment"] += 1
            continue
        if meta.get("split") not in SPLITS or category not in LABELS:
            flow["skip_target_split_or_category"] += 1
            continue
        flow["target_split_and_category"] += 1
        if not available(target["text"]) or str(meta.get("info_image.saved")) == "1":
            flow["skip_target_text_or_image"] += 1
            continue
        parent_key = target.get("reply-to")
        parent = posts.get(parent_key)
        if parent is None and parent_key:
            parent = posts.get(f"{parent_key}-post")
        if parent is None or parent["conversation_id"] != target["conversation_id"]:
            flow["skip_missing_same_thread_parent"] += 1
            continue
        if not available(parent["text"]) or str(parent["meta"].get("info_image.saved")) == "1":
            flow["skip_parent_text_or_image"] += 1
            continue
        t0, t1 = parent.get("timestamp"), target.get("timestamp")
        o0, o1 = parent["meta"].get("info_order"), meta.get("info_order")
        if isinstance(t0, (int, float)) and isinstance(t1, (int, float)) and t0 > t1:
            flow["skip_parent_later_timestamp"] += 1
            continue
        if isinstance(o0, (int, float)) and isinstance(o1, (int, float)) and o0 > o1:
            flow["skip_parent_later_thread_order"] += 1
            continue
        flow["parent_recovered"] += 1
        texts = [normalized(target["text"]), normalized(parent["text"])]
        if any(text in gold_texts for text in texts):
            flow["skip_exact_gold_overlap"] += 1
            continue
        near = any(gold_index.matches(text) for text in texts)
        kept.append({
            "idx": target["id"], "group": target["conversation_id"],
            "label": LABELS[category], "target": target["text"], "context": parent["text"],
            "near_gold": near, "split": meta["split"], "cad_category": category, "parent_id": parent["id"],
        })
    write_rows(DATA / "cad.jsonl", kept)
    result = dict(
        source=SOURCE, sha256=digest, source_rows=len(source),
        source_variant="ConvoKit contextual-abuse release, one stored primary label per entry",
        flow=dict(flow), n=len(kept), threads=len({row["group"] for row in kept}),
        labels=dict(Counter(row["cad_category"] for row in kept)),
        splits=dict(Counter(row["split"] for row in kept)),
        near_gold=sum(row["near_gold"] for row in kept),
    )
    write_json(OUTPUT / "cad_flow.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
