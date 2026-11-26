"""Create content-disjoint train/dev/calibration roles; seal fresh test separately."""
import argparse
import hashlib
import random
from pathlib import Path
from common import array_items, read, save, sha256


def source(annotations, images, groups=None):
    records = []
    groups = groups or {}
    for item in array_items(annotations, "images"):
        p = Path(images) / item["file_name"]
        if not p.is_file():
            raise FileNotFoundError("missing dataset image: %s" % p)
        key = str(p.resolve())
        if groups and key not in groups:
            raise ValueError("group manifest must cover every image: " + key)
        content_hash = sha256(p)
        records.append({"id": item["id"], "sha256": content_hash,
                        "group": str(groups.get(key, "sha256:" + content_hash))})
    return {"annotations": str(Path(annotations).resolve()), "annotations_sha256": sha256(annotations),
            "images": str(Path(images).resolve()), "records": records,
            "categories": sorted(array_items(annotations, "categories"), key=lambda x: x["id"])}


def disjoint(roles):
    for i, (name, role) in enumerate(roles.items()):
        for other, rhs in list(roles.items())[i + 1:]:
            for key in ("sha256", "group"):
                a = {r[key] for r in role["records"]}
                b = {r[key] for r in rhs["records"]}
                if a & b:
                    raise ValueError("%s/%s overlap by %s" % (name, other, key))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--fit-annotations", required=True)
    p.add_argument("--fit-images", required=True)
    p.add_argument("--dev-annotations", required=True)
    p.add_argument("--dev-images", required=True)
    p.add_argument("--calibration-images", type=int, default=512)
    p.add_argument("--groups", help="JSON absolute image path -> recording/session/site group; required for video data")
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--out", required=True)
    p = sub.add_parser("seal")
    p.add_argument("--public-manifest", required=True)
    p.add_argument("--test-annotations", required=True)
    p.add_argument("--test-images", required=True)
    p.add_argument("--groups")
    p.add_argument("--assert-unseen", action="store_true", required=True,
                   help="operator attests test was never used in calibration/model/optimizer choices")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    groups = read(a.groups) if a.groups else None
    if a.command == "prepare":
        fit, dev = source(a.fit_annotations, a.fit_images, groups), source(a.dev_annotations, a.dev_images, groups)
        if fit["categories"] != dev["categories"]:
            raise ValueError("train/dev category definitions differ")
        # Assign whole groups to calibration, preserving recording/session isolation.
        group_ids = sorted({r["group"] for r in fit["records"]})
        random.Random(a.seed).shuffle(group_ids)
        calibration_groups, count = set(), 0
        counts = {}
        for r in fit["records"]:
            counts[r["group"]] = counts.get(r["group"], 0) + 1
        for g in group_ids:
            if count >= a.calibration_images:
                break
            calibration_groups.add(g)
            count += counts[g]
        calib = dict(fit, records=[r for r in fit["records"] if r["group"] in calibration_groups])
        fit["records"] = [r for r in fit["records"] if r["group"] not in calibration_groups]
        roles = {"train": fit, "dev": dev, "calib": calib}
        if any(not role["records"] for role in roles.values()):
            raise ValueError("all roles must be nonempty; lower calibration count if necessary")
        disjoint(roles)
        save(a.out, {"schema": 1, "seed": a.seed, "roles": roles, "test_available_to_search": False,
                     "grouping": "explicit recording/session/site" if groups else "exact image content only; provide groups for correlated/video images"})
    else:
        public = read(a.public_manifest)
        test = source(a.test_annotations, a.test_images, groups)
        if test["categories"] != public["roles"]["train"]["categories"]:
            raise ValueError("held-out category definitions differ")
        # Public COCO val2017 has already driven model and calibration choices in this repo.
        if test["annotations_sha256"] == "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f":
            raise ValueError("existing COCO val2017 is development evidence, not an unseen test")
        disjoint(dict(public["roles"], test=test))
        save(a.out, {"schema": 1, "role": test, "public_manifest_sha256": sha256(a.public_manifest),
                     "operator_attests_unseen": True, "instruction": "store with independent judge account; never pass to tournament.py"})
    print(a.out)


if __name__ == "__main__":
    main()
