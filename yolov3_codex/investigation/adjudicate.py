"""Freeze artifacts before the hidden test; rank only externally measured, gated results."""
import argparse
import statistics
from pathlib import Path
from common import read, save, sha256


def dominates(a, b):
    # Accuracy, serial tail latency, energy, sustained throughput: all independently measured.
    aa = [a["map5095"], -a["latency_p95_ms"], -a["joules_per_image"], -a["watts"], a["fps"]]
    bb = [b["map5095"], -b["latency_p95_ms"], -b["joules_per_image"], -b["watts"], b["fps"]]
    return all(x >= y for x, y in zip(aa, bb)) and any(x > y for x, y in zip(aa, bb))


def gain_per_ms(ap, latency, base_ap, base_latency):
    gain, added = ap - base_ap, latency - base_latency
    if added <= 0:
        return {"delta_ap_pp": gain * 100, "added_ms": added, "ap_pp_per_added_ms": None,
                "classification": "accuracy gain with no latency increase" if gain > 0 else "tradeoff or no gain"}
    return {"delta_ap_pp": gain * 100, "added_ms": added, "ap_pp_per_added_ms": 100 * gain / added,
            "classification": "positive added latency"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--public-manifest", required=True)
    p.add_argument("--choices", required=True, help="JSON list {model,metadata,iou,conf,preprocess}")
    p.add_argument("--out", required=True)
    p = sub.add_parser("assemble")
    for flag in ["compiler", "float", "board", "throughput", "bootstrap", "entry", "out"]:
        p.add_argument("--" + flag, required=True)
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("rank")
    p.add_argument("--deployments", nargs="+", required=True)
    p.add_argument("--limits", required=True)
    p.add_argument("--baseline", required=True, help="a deployment.json with the same evaluation protocol")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.command == "freeze":
        if Path(a.out).exists():
            raise ValueError("frozen choice file already exists")
        choices = [{"model_sha256": sha256(c["model"]), "metadata_sha256": sha256(c["metadata"]),
                    "iou": c.get("iou", 0.45), "conf": c.get("conf", 0.001),
                    "preprocess": c.get("preprocess", "letterbox"), "mode": c.get("mode", "serial"),
                    "backend": c.get("backend", "dpu" if c["model"].endswith(".xmodel") else "torch")} for c in read(a.choices)]
        save(a.out, {"finalists": choices, "public_manifest_sha256": sha256(a.public_manifest),
                     "rule": "no optimizer changes after freeze; judge holds test; failed test runs require independent review"})
        return
    if a.command == "assemble":
        save(a.out, {"compiler": read(a.compiler), "float": read(getattr(a, "float")),
             "board": read(a.board), "throughput": read(a.throughput),
             "quantization_bootstrap": read(a.bootstrap), "entry": a.entry, "seed": a.seed})
        return
    limits = read(a.limits)
    base = read(a.baseline)["board"]
    rows = []
    for path in a.deployments:
        record = read(path)
        b, f = record["board"], record["float"]
        errors = []
        if not record["compiler"]["pass"]:
            errors.append("compiler gate")
        if record["compiler"].get("sha256") != b["model_sha256"]:
            errors.append("compiler verdict belongs to a different artifact")
        if not b.get("heldout") or not f.get("heldout"):
            errors.append("not independently held-out")
        if b["data_identity_sha256"] != f["data_identity_sha256"] or b["metadata_sha256"] != f["metadata_sha256"]:
            errors.append("unpaired float/INT8")
        if b["data_identity_sha256"] != base["data_identity_sha256"]:
            errors.append("baseline evaluated on different data")
        if b["mode"] != "serial" or b["backend"] != "dpu":
            errors.append("not serial hardware latency")
        if b["preprocess"] != f["preprocess"] or b["conf"] != f["conf"] or b["iou"] != f["iou"]:
            errors.append("pre/postprocessing mismatch")
        drops = {k: f["metrics"][k] - b["metrics"][k] for k in ["map50", "map5095"]}
        if any(d >= limits["max_quantization_drop_absolute"] for d in drops.values()):
            errors.append("INT8 accuracy drop target")
        confidence = record.get("quantization_bootstrap", {}).get("quantization_drop_95pct_interval", {})
        if any(k not in confidence or confidence[k][1] >= limits["max_quantization_drop_absolute"] for k in ["map50", "map5095"]):
            errors.append("paired quantization-drop uncertainty target")
        bootstrap = record.get("quantization_bootstrap", {})
        if bootstrap.get("samples", 0) < 1000:
            errors.append("final uncertainty needs at least 1000 bootstrap samples")
        if bootstrap.get("float_predictions_sha256") != f.get("predictions_sha256") or bootstrap.get("int8_predictions_sha256") != b.get("predictions_sha256"):
            errors.append("bootstrap prediction hashes do not match the scored artifacts")
        ceiling = limits["latency_ceiling_ms"] or limits["reference_serial_p95_ms"]
        if ceiling is None:
            errors.append("latency ceiling/reference has not been measured and locked")
        elif b["latency_p95_ms"] > ceiling:
            errors.append("latency ceiling")
        throughput = record["throughput"]
        if not throughput.get("heldout") or throughput["mode"] != "throughput" or throughput["backend"] != "dpu":
            errors.append("not held-out hardware throughput")
        if throughput["model_sha256"] != b["model_sha256"] or throughput["data_identity_sha256"] != b["data_identity_sha256"]:
            errors.append("unpaired throughput artifact/data")
        energy = throughput.get("power", {}).get("joules_per_image")
        if energy is None:
            errors.append("missing energy measurement")
        if throughput.get("power", {}).get("mean_selected_rails_w") is None:
            errors.append("missing measured watts")
        if limits.get("min_sustained_fps") and throughput["sustained_dataset_fps"] < limits["min_sustained_fps"]:
            errors.append("throughput floor")
        if limits.get("max_joules_per_image") and energy is not None and energy > limits["max_joules_per_image"]:
            errors.append("energy ceiling")
        if limits.get("max_selected_rails_w") and throughput.get("power", {}).get("mean_selected_rails_w", float("inf")) > limits["max_selected_rails_w"]:
            errors.append("power ceiling")
        row = {"source": path, "entry": record.get("entry"), "seed": record.get("seed"), "map5095": b["metrics"]["map5095"], "map50": b["metrics"]["map50"],
            "latency_p95_ms": b["latency_p95_ms"], "fps": throughput["sustained_dataset_fps"],
            "joules_per_image": energy, "quantization_drop": drops, "errors": errors,
            "watts": throughput.get("power", {}).get("mean_selected_rails_w"),
            "gain": gain_per_ms(b["metrics"]["map5095"], b["latency_p95_ms"], base["metrics"]["map5095"], base["latency_p95_ms"])}
        rows.append(row)
    feasible = [r for r in rows if not r["errors"]]
    frontier = [r for r in feasible if not any(dominates(other, r) for other in feasible)]
    entries = {}
    aggregate_points = []
    for entry in {r["entry"] for r in rows if r["entry"] is not None}:
        group = [r for r in rows if r["entry"] == entry]
        seeds = [r["seed"] for r in group]
        values = [r["map5095"] for r in group]
        entries[entry] = {"seeds": seeds, "expected_seeds_complete": len(seeds) == 3 and set(seeds) == {17,29,43},
            "mean_ap5095": statistics.mean(values), "sample_sd_ap5095": statistics.stdev(values) if len(values)>1 else None,
            "eligible_seeds": sum(not r["errors"] for r in group)}
        if entries[entry]["expected_seeds_complete"] and entries[entry]["eligible_seeds"] == 3:
            aggregate_points.append({"entry": entry, "map5095": statistics.mean(values),
                "latency_p95_ms": max(r["latency_p95_ms"] for r in group),
                "joules_per_image": statistics.mean(r["joules_per_image"] for r in group),
                "watts": statistics.mean(r["watts"] for r in group), "fps": min(r["fps"] for r in group)})
    entry_frontier = [r for r in aggregate_points if not any(dominates(o,r) for o in aggregate_points)]
    save(a.out, {"results": rows, "per_seed_frontier_descriptive_only": frontier, "pareto_frontier": entry_frontier,
                 "entry_seed_summary": entries,
                 "winner": None if not entry_frontier else "three-seed entry Pareto set; canonical seed 17 is the predeclared deployment seed"})
    print(a.out, len(entry_frontier), "eligible three-seed entry Pareto points")


if __name__ == "__main__":
    main()
