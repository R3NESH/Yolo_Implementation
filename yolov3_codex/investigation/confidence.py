"""Paired image/recording bootstrap of a frozen float/INT8 prediction pair.

Repeated sampled images receive new IDs: simply repeating COCOeval.imgIds is invalid
because COCOeval deduplicates them. Run only in the independent judge's environment.
"""
import argparse
from collections import defaultdict
import copy
import numpy as np
from common import array_items, coco_score, read, save, sha256


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--float-predictions", required=True)
    ap.add_argument("--int8-predictions", required=True)
    ap.add_argument("--groups", help="JSON image ID -> recording/session group")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.samples < 20:
        ap.error("at least 20 bootstrap samples required; use >=1000 for final uncertainty")
    gt = read(a.annotations)
    predictions = [read(a.float_predictions), read(a.int8_predictions)]
    images = {i["id"]: i for i in gt["images"]}
    anns = defaultdict(list)
    for ann in gt["annotations"]:
        anns[ann["image_id"]].append(ann)
    pred_by_id = [defaultdict(list), defaultdict(list)]
    for index in [0, 1]:
        for p in predictions[index]:
            pred_by_id[index][p["image_id"]].append(p)
    supplied = read(a.groups) if a.groups else {}
    if supplied and any(str(i) not in supplied for i in images):
        raise ValueError("group file must cover every scored image")
    groups = defaultdict(list)
    for ident in images:
        groups[supplied.get(str(ident), str(ident))].append(ident)
    keys = sorted(groups)
    rng = np.random.default_rng(a.seed)
    drops = []
    for _ in range(a.samples):
        dataset = {"info": {}, "images": [], "annotations": [], "categories": gt["categories"]}
        pp = [[], []]
        for sampled in rng.choice(keys, size=len(keys), replace=True):
            for old_id in groups[sampled]:
                new_id = len(dataset["images"]) + 1
                dataset["images"].append(dict(images[old_id], id=new_id))
                for ann in anns[old_id]:
                    dataset["annotations"].append(dict(ann, id=len(dataset["annotations"]) + 1, image_id=new_id))
                for index in [0, 1]:
                    pp[index].extend(dict(p, image_id=new_id) for p in pred_by_id[index][old_id])
        scores = [coco_score(dataset, p, [i["id"] for i in dataset["images"]]) for p in pp]
        drops.append([scores[0][k] - scores[1][k] for k in ["map50", "map5095"]])
    values = np.asarray(drops)
    save(a.out, {"samples": a.samples, "grouped": bool(supplied), "seed": a.seed,
        "float_predictions_sha256": sha256(a.float_predictions), "int8_predictions_sha256": sha256(a.int8_predictions),
        "quantization_drop_95pct_interval": {k: np.percentile(values[:, j], [2.5, 97.5]).tolist() for j, k in enumerate(["map50", "map5095"])},
        "interpretation": "conditional on frozen trained models; report cross-seed variation separately; no test-driven retuning"})


if __name__ == "__main__":
    main()
