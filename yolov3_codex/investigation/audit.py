"""Read raw checkpoints/COCO labels; audit anchors and saved development failure cases."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from common import REPO, array_items, load_model, save, sha256, coco_score


def failure_cases(annotation_path, predictions, ids):
    """Descriptive greedy matches at confidence .25/IoU .5, not a COCO AP decomposition."""
    wanted = set(ids)
    images = {i["id"]: i["file_name"] for i in array_items(annotation_path, "images") if i["id"] in wanted}
    names = {c["id"]: c["name"] for c in array_items(annotation_path, "categories")}
    truth = {}
    for a in array_items(annotation_path, "annotations"):
        if a["image_id"] in wanted and not a.get("iscrowd", 0):
            truth.setdefault(a["image_id"], []).append(a)
    matches, fp = set(), 0
    for p in sorted((d for d in predictions if d["score"] >= .25), key=lambda d: -d["score"]):
        x, y, w, h = p["bbox"]
        best, best_iou = None, 0
        for a in truth.get(p["image_id"], []):
            if a["id"] in matches or a["category_id"] != p["category_id"]:
                continue
            xx, yy, ww, hh = a["bbox"]
            inter = max(0, min(x + w, xx + ww) - max(x, xx)) * max(0, min(y + h, yy + hh) - max(y, yy))
            iou = inter / max(w * h + ww * hh - inter, 1e-9)
            if iou > best_iou:
                best, best_iou = a, iou
        if best is not None and best_iou >= .5:
            matches.add(best["id"])
        else:
            fp += 1
    misses = [{"image_id": a["image_id"], "file_name": images[a["image_id"]], "annotation_id": a["id"],
               "class": names[a["category_id"]], "bbox": a["bbox"], "area": a["area"]}
              for annotations in truth.values() for a in annotations if a["id"] not in matches]
    return {"method": "diagnostic greedy score>=0.25, IoU>=0.5; crowd ignored, not official FP/error taxonomy",
            "missed_by_class": dict(Counter(m["class"] for m in misses)), "unmatched_predictions": fp,
            "misses": sorted(misses, key=lambda m: m["area"])[:100]}


def activation_sites(module):
    # Conv.default_act is shared: .modules() counts one object even at many execution sites.
    counts = Counter()
    for child in module._modules.values():
        if child is not None:
            if type(child).__name__ in {"SiLU", "LeakyReLU", "Hardswish"}:
                counts[type(child).__name__] += 1
            counts.update(activation_sites(child))
    return counts


def labels(path, size):
    images = {i["id"]: (i["width"], i["height"]) for i in array_items(path, "images")}
    counts, sizes = Counter(), Counter()
    wh, invalid, clipped = [], 0, 0
    for a in array_items(path, "annotations"):
        if a.get("iscrowd", 0):
            continue
        x, y, w, h = a["bbox"]
        iw, ih = images[a["image_id"]]
        if min(w, h, iw, ih) <= 0:
            invalid += 1
            continue
        clipped += int(x < 0 or y < 0 or x + w > iw + 1 or y + h > ih + 1)
        counts[a["category_id"]] += 1
        area = a.get("area", w * h)
        sizes["small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"] += 1
        gain = size / max(iw, ih)
        wh.append((w * gain, h * gain))
    anchors = np.array([[10,13],[16,30],[33,23],[30,61],[62,45],[59,119],[116,90],[156,198],[373,326]], dtype=np.float32)
    wh = np.asarray(wh, np.float32)
    r = wh[:, None] / anchors[None]
    best = np.minimum(r, 1 / r).min(2).max(1)
    return {"path": str(path), "sha256": sha256(path), "images": len(images),
            "noncrowd_instances": sum(counts.values()), "class_counts_by_coco_id": dict(counts),
            "area_counts": dict(sizes), "invalid_nonpositive_boxes": invalid,
            "boxes_beyond_image": clipped, "input_size": size,
            "stock_anchor_ratio_bpr_threshold4": float((best > 0.25).mean()),
            "objects_with_projected_side_under2px": int((wh.min(1) < 2).sum()),
            "note": "BPR is a geometric label-assignment upper bound, not measured detection recall; no random scale jitter."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--predictions", nargs="*", default=[])
    ap.add_argument("--diagnostic-images", type=int, default=100)
    args = ap.parse_args()
    report = {"labels": labels(args.annotations, args.imgsz), "checkpoints": [], "development_diagnostics": []}
    for path in args.checkpoints:
        m = load_model(path)
        h = m.model[-1]
        report["checkpoints"].append({"path": path, "sha256": sha256(path), "nc": h.nc,
            "names": m.names, "parameters": sum(p.numel() for p in m.parameters()),
            "activation_counts": dict(activation_sites(m)),
            "strides": h.stride.tolist(), "anchors_pixels": (h.anchors * h.stride[:, None, None]).tolist(),
            "convolution_weight_shapes": {name: list(module.weight.shape) for name, module in m.named_modules() if type(module).__name__ == "Conv2d"}})
    # These are explicitly reused public validation images, never labeled a held-out test.
    ids = sorted(i["id"] for i in array_items(args.annotations, "images"))[:args.diagnostic_images]
    for path in args.predictions:
        selected = [d for d in array_items(path) if d["image_id"] in set(ids)]
        metrics = coco_score(args.annotations, selected, ids)
        report["development_diagnostics"].append({"path": path, "sha256": sha256(path), "image_ids": ids,
            "selection": "first sorted IDs; descriptive, not an independent test", "predictions": len(selected), "metrics": metrics,
            "failure_cases": failure_cases(args.annotations, selected, ids)})
    save(args.out, report)
    print("audit ->", args.out)
    print(report["labels"])


if __name__ == "__main__":
    main()
