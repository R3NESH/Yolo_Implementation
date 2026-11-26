"""External PyCOCO/VART judge; same geometry and decode for float and board runs.

Timing starts with an image already in CPU RAM. It includes preprocessing, DPU wait,
output dequantization, decode and NMS; it excludes camera transport and disk reads.
Serial mode runs one active image even when the deployed bitstream has fixed batch 6.
Throughput mode fills that batch; batch duration is never reported as duration/batch latency.
"""
import argparse
import contextlib
import math
import threading
import time
from pathlib import Path
import numpy as np
from common import REPO, array_items, bootstrap, coco_score, configure_decode, data_identity, read, save, sha256


class Power(threading.Thread):
    def __init__(self, rails):
        super().__init__(daemon=True)
        if len({r["name"] for r in rails}) != len(rails) or len({r["path"] for r in rails}) != len(rails):
            raise ValueError("power rail names and paths must be unique")
        self.rails, self.samples, self.done = rails, [], threading.Event()
        self.error = None

    def run(self):
        try:
            while not self.done.is_set():
                watts = {r["name"]: float(Path(r["path"]).read_text()) * r.get("scale_to_watts", 1e-6) for r in self.rails}
                if any(w < 0 or not math.isfinite(w) for w in watts.values()):
                    raise ValueError("invalid power sensor value")
                self.samples.append({"t": time.perf_counter(), "rails_w": watts, "sum_w": sum(watts.values())})
                self.done.wait(0.5)
        except Exception as error:
            self.error = error


class TorchBackend:
    batch = 1
    channels_first = True

    def __init__(self, weights, device):
        bootstrap()
        import torch
        from export_dpu_wrapper_AB3 import YOLOv3DPUWrapper
        self.torch, self.device = torch, device
        torch.set_num_threads(1)
        self.model = YOLOv3DPUWrapper(str(weights), device=device).to(device).eval()

    def __call__(self, arrays):
        torch = self.torch
        with torch.no_grad():
            out = self.model(torch.from_numpy(np.stack(arrays)).to(self.device))
            return [[np.transpose(o[k].detach().cpu().numpy(), (1, 2, 0)) for o in out] for k in range(len(arrays))]


class DpuBackend:
    def __init__(self, path, meta):
        from board_access import require_board_lock
        require_board_lock()
        import xir
        import vart
        from compile_gate import inspect
        gate = inspect(path)
        if not gate["pass"]:
            raise ValueError("DPU graph rejected: " + str(gate["unsupported_or_internal_cpu_ops"]))
        self.graph = xir.Graph.deserialize(str(path))  # keep alive for runner's raw pointers
        sub = [s for s in self.graph.get_root_subgraph().toposort_child_subgraph()
               if s.has_attr("device") and s.get_attr("device").upper() == "DPU"][0]
        self.runner = vart.Runner.create_runner(sub, "run")
        self.inputs, self.outputs = self.runner.get_input_tensors(), self.runner.get_output_tensors()
        if len(self.inputs) != 1:
            raise ValueError("expected one input tensor")
        self.batch = self.inputs[0].dims[0]
        self.channels_first = self.inputs[0].dims[1] == 3
        size = meta["input_size"]
        shape = list(self.inputs[0].dims)
        if sorted(shape[1:]) != sorted([3, size, size]):
            raise ValueError("metadata/input tensor dimensions disagree")
        self.inbuf = [np.zeros(tuple(t.dims), np.int8) for t in self.inputs]
        self.outbuf = [np.zeros(tuple(t.dims), np.int8) for t in self.outputs]
        self.in_scale = 2.0 ** self.inputs[0].get_attr("fix_point")
        self.out_scales = [2.0 ** (-t.get_attr("fix_point")) for t in self.outputs]
        self.channels = (len(meta["category_ids"]) + 5) * len(meta["anchors_pixels"][0]) if meta["family"] == "v3" else 64 + len(meta["category_ids"])

    def __call__(self, arrays):
        self.inbuf[0].fill(0)  # deterministic unused fixed-batch slots
        for k, arr in enumerate(arrays):
            self.inbuf[0][k] = np.clip(np.rint(arr * self.in_scale), -128, 127).astype(np.int8)
        job = self.runner.execute_async(self.inbuf, self.outbuf)
        status = self.runner.wait(job)
        if status not in (0, None):
            raise RuntimeError("VART wait failed: %s" % status)
        results = []
        for k in range(len(arrays)):
            features = []
            for arr, scale in zip(self.outbuf, self.out_scales):
                fm = arr[k]
                if fm.shape[-1] != self.channels:
                    if fm.shape[0] != self.channels:
                        raise ValueError("unexpected raw head shape: %s" % (fm.shape,))
                    fm = np.transpose(fm, (1, 2, 0))
                features.append(fm.astype(np.float32) * scale)
            results.append(features)
        return results


def evaluate(model, meta, role, backend="torch", mode="serial", repeats=1, warmup=10,
             conf=0.001, iou=0.45, max_det=300, device="cpu", rails=None, preprocess="letterbox"):
    import cv2
    yd = configure_decode(meta)
    # The verified v8 geometry helper works for both raw head families.
    import yolov8_decode as geometry
    engine = TorchBackend(model, device) if backend == "torch" else DpuBackend(model, meta)
    records = role["records"]
    if not records:
        raise ValueError("empty evaluation role")
    ids = {r["id"] for r in records}
    filenames = {i["id"]: i["file_name"] for i in array_items(role["annotations"], "images") if i["id"] in ids}
    count = 1 if mode == "serial" else engine.batch

    def run_group(group):
        # Disk reads deliberately excluded from inference timing, identically for all candidates.
        frames = [cv2.imread(str(Path(role["images"]) / filenames[r["id"]])) for r in group]
        if any(f is None for f in frames):
            raise ValueError("unreadable image; refusing to silently skip evaluation samples")
        t0 = time.perf_counter()
        arr, geom = [], []
        for f in frames:
            if preprocess == "letterbox":
                a, gain, pad = geometry.letterbox(f, meta["input_size"], channels_first=engine.channels_first)
            else:
                a = yd.preprocess(f, meta["input_size"], engine.channels_first)
                gain, pad = None, None
            arr.append(np.ascontiguousarray(a))
            geom.append((gain, pad))
        t1 = time.perf_counter()
        heads = engine(arr)
        t2 = time.perf_counter()
        results = []
        for record, frame, features, (gain, pad) in zip(group, frames, heads, geom):
            height, width = frame.shape[:2]
            boxes, scores, classes = yd.decode_all(features, conf_thresh=conf,
                scale_x=1.0 if gain else width / meta["input_size"],
                scale_y=1.0 if gain else height / meta["input_size"])
            if gain:
                geometry.unletterbox_boxes(boxes, gain, pad)
            yd.clip_boxes(boxes, width, height)
            keep = yd.nms_per_class(boxes, scores, classes, iou, max_det)
            for k in keep:
                cat = meta["category_ids"][int(classes[k])]
                if cat is not None:
                    results.append({"image_id": record["id"], "category_id": cat,
                                    "bbox": [round(float(v), meta.get("coco_bbox_decimals", 12)) for v in boxes[k]],
                                    "score": round(float(scores[k]), meta.get("coco_score_decimals", 12))})
        t3 = time.perf_counter()
        return results, [t1 - t0, t2 - t1, t3 - t2, t3 - t0]

    for _ in range(warmup):
        run_group(records[:count])
    sampler = Power(rails) if rails else None
    if sampler:
        sampler.start()
    predictions, timings, measured_images = [], [], 0
    wall0 = time.perf_counter()
    try:
        for repeat in range(repeats):
            for start in range(0, len(records), count):
                group = records[start:start + count]
                pred, timing = run_group(group)
                if repeat == 0:
                    predictions.extend(pred)
                timings.append((len(group), timing))
                measured_images += len(group)
    finally:
        if sampler:
            sampler.done.set()
            sampler.join()
    wall_s = time.perf_counter() - wall0
    # Conservative per-frame compute latency: completion of the whole submitted batch.
    durations = [t[3] * 1000 for n, t in timings for _ in range(n)]
    compute_s = sum(t[3] for _, t in timings)
    summary = {"backend": backend, "mode": mode, "fixed_dpu_batch": engine.batch,
        "active_batch": count, "images": len(records), "repeats": repeats, "warmup_batches": warmup,
        "preprocess": preprocess, "conf": conf, "iou": iou, "max_det": max_det,
        "latency_p50_ms": float(np.percentile(durations, 50)), "latency_p95_ms": float(np.percentile(durations, 95)),
        "latency_definition": "CPU-RAM input to complete batch output, including preproc, DPU wait/dequant, decode/NMS; no camera/arrival queue or disk",
        "compute_fps": measured_images / compute_s, "sustained_dataset_fps": measured_images / wall_s,
        "amortized_compute_ms_per_image": compute_s * 1000 / measured_images,
        "phase_ms_per_image": dict(zip(["preprocess", "forward_and_dequant", "decode_nms"],
             [sum(t[k] for _, t in timings) * 1000 / measured_images for k in range(3)])),
        "raw_batch_timings": [{"n": n, "seconds": t} for n, t in timings],
        "wall_seconds": wall_s, "metrics": coco_score(role["annotations"], predictions, ids)}
    if sampler:
        if sampler.error:
            raise RuntimeError("power sensor failed: " + str(sampler.error))
        if len(sampler.samples) < 2:
            raise RuntimeError("at least two power samples are required")
        summary["power"] = {"rails": rails, "samples": sampler.samples,
            "mean_selected_rails_w": float(np.mean([s["sum_w"] for s in sampler.samples])),
            "joules_per_image": float(np.mean([s["sum_w"] for s in sampler.samples])) * wall_s / measured_images,
            "scope": "sum of explicitly reviewed non-overlapping rails; not wall-plug power; disk/data walk included"}
    return summary, predictions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--backend", choices=["torch", "dpu"], default="torch")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--frozen", help="frozen finalist hashes; mandatory for held-out evaluation")
    ap.add_argument("--role", choices=["dev"], default="dev")
    ap.add_argument("--mode", choices=["serial", "throughput"], default="serial")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--preprocess", choices=["letterbox", "resize"], default=None)
    ap.add_argument("--power-rails", help="JSON list of non-overlapping {name,path,scale_to_watts} rails")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if read(a.metadata).get("family") != "v3":
        ap.error("current user scope permits YOLOv3 only")
    meta = read(a.metadata)
    a.preprocess = a.preprocess or ("resize" if meta["preprocess"] == "resize_rgb_0_1" else "letterbox")
    public = read(a.manifest)
    model_hash, meta_hash = sha256(a.model), sha256(a.metadata)
    if a.heldout:
        if not a.frozen:
            ap.error("--frozen required before any test data are evaluated")
        frozen = read(a.frozen)
        choice = {"model_sha256": model_hash, "metadata_sha256": meta_hash,
                  "iou": a.iou, "conf": a.conf, "preprocess": a.preprocess,
                  "mode": a.mode, "backend": a.backend}
        if choice not in frozen["finalists"]:
            raise ValueError("artifact/postprocessing is not among frozen finalists")
        if public["public_manifest_sha256"] != frozen["public_manifest_sha256"]:
            raise ValueError("held-out and finalist public-data provenance disagree")
        receipt = Path(a.frozen).parent / ("test-receipt-" + model_hash + "-" + a.backend + "-" + a.mode + ".json")
        with receipt.open("x") as f:
            import json
            json.dump({"status": "started", "choice": choice, "sealed_manifest_sha256": sha256(a.manifest)}, f)
        role = public["role"]
    else:
        role = public["roles"]["dev"]
    if role.get("annotations_sha256") and sha256(role["annotations"]) != role["annotations_sha256"]:
        raise ValueError("annotation contents changed after manifest creation")
    if a.repeats < 1 or a.warmup < 0:
        ap.error("repeats >=1 and warmup >=0 required")
    summary, predictions = evaluate(a.model, read(a.metadata), role, a.backend, a.mode,
        a.repeats, a.warmup, a.conf, a.iou, device=a.device,
        rails=read(a.power_rails) if a.power_rails else None, preprocess=a.preprocess)
    summary.update({"model_sha256": model_hash, "metadata_sha256": meta_hash,
                    "manifest_sha256": sha256(a.manifest), "data_identity_sha256": data_identity(role), "heldout": a.heldout})
    save(str(a.out) + ".predictions.json", predictions)
    summary["predictions_sha256"] = sha256(str(a.out) + ".predictions.json")
    save(a.out, summary)
    print(a.out, summary["metrics"]["map5095"], "AP;", summary["latency_p95_ms"], "ms p95")


if __name__ == "__main__":
    main()
