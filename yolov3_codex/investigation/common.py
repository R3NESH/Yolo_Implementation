"""Shared, local-only utilities for the VCK190 investigation (Python >= 3.8)."""
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent
REPO = MODEL_ROOT.parent


def bootstrap():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "codex-vck190-mpl"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "codex-vck190-yolo"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(MODEL_ROOT))
    sys.path.append(str(MODEL_ROOT / "vitis_compat"))
    sys.path.append(str(MODEL_ROOT / "vitis_compat/site"))
    # New setuptools versions removed pkg_resources; this repo only uses parse_version.
    if importlib.util.find_spec("pkg_resources") is None:
        from packaging.version import parse
        mod = types.ModuleType("pkg_resources")
        mod.__spec__ = importlib.util.spec_from_loader("pkg_resources", loader=None)
        mod.parse_version = parse
        sys.modules["pkg_resources"] = mod


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def data_identity(role):
    payload = {"annotations_sha256": role.get("annotations_sha256") or sha256(role["annotations"]),
               "records": sorted([{"id": r["id"], "sha256": r["sha256"]} for r in role["records"]], key=lambda r: r["id"])}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def array_items(path, key=None):
    """Stream a JSON array, or a top-level COCO array, without loading predictions/train JSON.

    The COCO keys used here cannot occur inside earlier scalar strings in canonical COCO.
    Input is trusted local dataset JSON, not an arbitrary nested JSON query language.
    """
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf = ""
        eof = False
        pattern = re.compile(r'"' + re.escape(key) + r'"\s*:\s*\[') if key else re.compile(r"\[")
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                raise ValueError("array not found: %s in %s" % (key, path))
            buf += chunk
            match = pattern.search(buf)
            if match:
                buf = buf[match.end():]
                break
            buf = buf[-256:]
        while True:
            buf = buf.lstrip()
            if buf.startswith(","):
                buf = buf[1:].lstrip()
            if buf.startswith("]"):
                return
            try:
                item, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                if eof:
                    raise ValueError("truncated JSON array in %s" % path)
                chunk = f.read(1024 * 1024)
                eof = not chunk
                buf += chunk
                continue
            yield item
            buf = buf[end:]


def load_model(weights, device="cpu"):
    bootstrap()
    import torch
    try:
        checkpoint = torch.load(str(weights), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(weights), map_location="cpu")
    model = checkpoint.get("ema") or checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
    if model is None:
        raise ValueError("checkpoint contains no model")
    return model.float().to(device)


def metadata(model, size, category_ids):
    head = model.model[-1]
    if len(category_ids) != head.nc:
        raise ValueError("category mapping and detector class count disagree")
    return {"family": "v3", "input_size": size, "category_ids": category_ids,
            "anchors_pixels": (head.anchors.detach().cpu() * head.stride.detach().cpu()[:, None, None]).tolist(),
            "strides": head.stride.detach().cpu().tolist(), "preprocess": "letterbox114_rgb_0_1",
            "decode": "yolov5_lineage_2sigmoid_squared", "decode_policy": "full_then_threshold", "class_offset": 0}


def configure_decode(meta):
    """Use the already verified project decoders; make v3 anchors/size explicit per artifact."""
    sys.path.insert(0, str(REPO / "host_vck190"))
    import importlib
    import numpy as np
    family = meta["family"]
    if family not in {"v3", "v8"}:
        raise ValueError("unsupported model family")
    yd = importlib.import_module("yolo_decode" if family == "v3" else "yolov8_decode")
    # Restore the project implementation before selecting a policy in a long-lived process.
    if not hasattr(yd, "_project_decode_grid"):
        yd._project_decode_grid = yd.decode_grid
    yd.decode_grid = yd._project_decode_grid
    yd.INPUT_SIZE = int(meta["input_size"])
    if family == "v3":
        yd.NUM_CLASSES = len(meta["category_ids"])
        yd.NO = yd.NUM_CLASSES + 5
        yd.ANCHORS = {int(yd.INPUT_SIZE / s): np.asarray(a, np.float32)
                      for s, a in zip(meta["strides"], meta["anchors_pixels"])}
        yd.NA = len(meta["anchors_pixels"][0])
        yd._GRIDS, yd._ANCHOR_MAPS = {}, {}
        for g, anchors in yd.ANCHORS.items():
            row, col = np.mgrid[0:g, 0:g]
            grid = np.stack((col, row), -1).reshape(g, g, 1, 2).astype(np.float32)
            yd._GRIDS[g] = np.broadcast_to(grid, (g, g, yd.NA, 2)).copy()
            yd._ANCHOR_MAPS[g] = np.broadcast_to(anchors.reshape(1, 1, yd.NA, 2), (g, g, yd.NA, 2)).copy()
    else:
        yd.NUM_CLASSES = len(meta["category_ids"])
        yd.NO = 4 * yd.REG_MAX + yd.NUM_CLASSES
    if meta.get("decode_policy") == "full_then_threshold":
        from full_decode import install
        install(yd, meta)
    return yd


def coco_score(annotation_path, predictions, ids):
    import contextlib
    import io
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        if isinstance(annotation_path, dict):
            gt = COCO()
            gt.dataset = annotation_path
            gt.createIndex()
        else:
            gt = COCO(str(annotation_path))
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": []}
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = sorted(ids)
        ev.params.catIds = sorted(gt.getCatIds())
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    names = ["map5095", "map50", "map75", "ap_small", "ap_medium", "ap_large",
             "ar1", "ar10", "ar100", "ar_small", "ar_medium", "ar_large"]
    result = dict(zip(names, map(float, ev.stats)))
    result["per_class_ap5095"] = {}
    for k, cat in enumerate(ev.params.catIds):
        values = ev.eval["precision"][:, :, k, 0, -1]
        values = values[values >= 0]
        result["per_class_ap5095"][gt.cats[cat]["name"]] = float(np.mean(values)) if values.size else None
    return result
