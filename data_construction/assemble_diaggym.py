"""
Sort events by time (earliest record per repeated exam only), split train/test.
Test set: 1 case per disease (disease-wise sampling, same as paper).
"""
import json, random
from collections import defaultdict
from pathlib import Path

IN_PATH = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_filtered.json"
TRAIN_OUT = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_train_data.json"
TEST_OUT = "/ThetaAI/wenna/survey/diaggym_repro/data/processed/diaggym_test_data.json"

random.seed(42)


def dedup_events(events: list) -> list:
    """Keep earliest record per exam label."""
    by_label = defaultdict(list)
    for ev in events:
        by_label[ev["data"]["label"]].append(ev)
    deduped = []
    for label, evs in by_label.items():
        earliest = min(evs, key=lambda e: e["time"])
        deduped.append(earliest)
    deduped.sort(key=lambda e: e["time"])
    return deduped


def normalize_diagnosis(dx: str) -> str:
    return dx.strip().lower().split("\n")[0][:120]


def main():
    print("Loading filtered data ...")
    with open(IN_PATH) as f:
        data = json.load(f)
    print(f"  {len(data)} records")

    kept = {}
    for nid, rec in data.items():
        rec["events"] = dedup_events(rec["events"])
        if rec["events"]:
            kept[nid] = rec
    print(f"  After event dedup: {len(kept)} records")

    disease_groups = defaultdict(list)
    for nid, rec in kept.items():
        key = normalize_diagnosis(rec["discharge_diagnosis"])
        disease_groups[key].append(nid)

    test_ids = set()
    for nids in disease_groups.values():
        test_ids.add(random.choice(nids))

    train_data = {k: v for k, v in kept.items() if k not in test_ids}
    test_data = {k: v for k, v in kept.items() if k in test_ids}

    print(f"  Train: {len(train_data)}, Test: {len(test_data)} (diseases: {len(test_ids)})")

    Path(TRAIN_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(TRAIN_OUT, "w") as f:
        json.dump(train_data, f)
    with open(TEST_OUT, "w") as f:
        json.dump(test_data, f)
    print(f"Saved train -> {TRAIN_OUT}")
    print(f"Saved test  -> {TEST_OUT}")


if __name__ == "__main__":
    main()
