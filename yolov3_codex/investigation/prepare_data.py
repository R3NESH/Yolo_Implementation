"""Portable COCO manifest and optional YOLO-label preparation. Never downloads data."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
from common import MODEL_ROOT, HERE, array_items


def yolo_labels(root, split, annotations_root=None):
    source = (annotations_root or root / "annotations") / ("instances_" + split + ".json")
    images = {i["id"]: i for i in array_items(source, "images")}
    categories = sorted(array_items(source, "categories"), key=lambda c: c["id"])
    if len(categories) != 80:
        raise ValueError("expected all 80 canonical COCO classes")
    mapping = {c["id"]: i for i, c in enumerate(categories)}
    rows = defaultdict(list)
    for a in array_items(source, "annotations"):
        if a.get("iscrowd", 0) or min(a["bbox"][2:]) <= 0:
            continue
        image = images[a["image_id"]]
        iw, ih = image["width"], image["height"]
        x, y, w, h = a["bbox"]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(iw, x + w), min(ih, y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        values = ((x1+x2)/(2*iw), (y1+y2)/(2*ih), (x2-x1)/iw, (y2-y1)/ih)
        rows[a["image_id"]].append(str(mapping[a["category_id"]]) + " " + " ".join("%.6f" % v for v in values))
    destination = root / "labels" / split
    destination.mkdir(parents=True, exist_ok=True)
    for ident, image in images.items():
        text = "\n".join(rows.get(ident, []))
        (destination / (Path(image["file_name"]).stem + ".txt")).write_text(text + ("\n" if text else ""))
    print(split, len(images), "YOLO label files; class 0 is person")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=MODEL_ROOT / "data/codex_coco.yaml")
    parser.add_argument("--coco-root", type=Path)
    parser.add_argument("--annotations-root", type=Path, help="optional separate read-only annotation directory on the original workstation")
    parser.add_argument("--out", type=Path, default=HERE / "codex_public_manifest.json")
    parser.add_argument("--write-yolo-labels", action="store_true")
    parser.add_argument("--labels-only", action="store_true")
    args = parser.parse_args()
    import yaml
    data = yaml.safe_load(args.data.read_text())
    raw = str(args.coco_root) if args.coco_root else os.path.expandvars(os.path.expanduser(data["path"]))
    if "$" in raw:
        parser.error("set COCO_ROOT or supply --coco-root; see HANDOFF.md")
    root = Path(raw).resolve()
    annotations = args.annotations_root.resolve() if args.annotations_root else root / "annotations"
    for split in ["train2017", "val2017"]:
        if not (root / "images" / split).is_dir() or not (annotations / ("instances_" + split + ".json")).is_file():
            parser.error("missing COCO images/annotations under " + str(root))
    if args.write_yolo_labels or args.labels_only:
        for split in ["train2017", "val2017"]:
            yolo_labels(root, split, annotations)
    if not args.labels_only:
        subprocess.run([sys.executable, str(HERE / "data_manifest.py"), "prepare",
            "--fit-annotations", str(annotations / "instances_train2017.json"),
            "--fit-images", str(root / data["train"]),
            "--dev-annotations", str(annotations / "instances_val2017.json"),
            "--dev-images", str(root / data["val"]), "--calibration-images", "512", "--out", str(args.out)], check=True)


if __name__ == "__main__":
    main()
